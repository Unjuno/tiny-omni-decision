"""Read only the central directory of the official BSD35k-CS audio ZIP via HTTP Range."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

try:
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_MD5 as BSD10K_METADATA_MD5,
    )
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD10K_METADATA_SHA256,
    )
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        METADATA_MEMBER as BSD10K_METADATA_MEMBER,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_MD5 as BSD35K_METADATA_MD5,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD35K_METADATA_SHA256,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        METADATA_MEMBER as BSD35K_METADATA_MEMBER,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        _read_pinned_csv,
        audit_metadata,
        candidate_train_rows,
    )
except ModuleNotFoundError:  # Executed as a standalone script from this directory.
    from audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_MD5 as BSD10K_METADATA_MD5,
    )
    from audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD10K_METADATA_SHA256,
    )
    from audit_bsd10k_metadata import (
        METADATA_MEMBER as BSD10K_METADATA_MEMBER,
    )
    from audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_MD5 as BSD35K_METADATA_MD5,
    )
    from audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD35K_METADATA_SHA256,
    )
    from audit_bsd35kcs_metadata import (
        METADATA_MEMBER as BSD35K_METADATA_MEMBER,
    )
    from audit_bsd35kcs_metadata import (
        _read_pinned_csv,
        audit_metadata,
        candidate_train_rows,
    )

BSD35K_AUDIO_URL = "https://zenodo.org/records/19187100/files/audio.zip?download=1"
BSD35K_AUDIO_BYTES = 35_091_942_026
BSD35K_AUDIO_MD5 = "d47968c99ad4e93a081f380b2d273acd"
BSD10K_METADATA_MD5 = "4c62c705fc39b83cd351098ab314274c"
BSD10K_METADATA_SHA256 = "c090b97e5cdac221f867d5a970b0a8326833e57cfe586c5886494170b25413f1"
BSD10K_METADATA_MEMBER = "metadata/BSD10k_metadata.csv"


class HTTPRangeReader:
    """Small seekable file adapter for ZIP central-directory reads over HTTP Range."""

    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.position = 0
        self.bytes_received = 0
        self.requests = 0

    def seekable(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self.position + offset
        elif whence == 2:
            position = self.size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        end_position = (
            self.size if size is None or size < 0 else min(self.position + size, self.size)
        )
        if end_position <= self.position:
            return b""
        start = self.position
        end = end_position - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            if response.status != 206:
                raise OSError(f"server did not honor Range request (HTTP {response.status})")
            content_range = response.headers.get("Content-Range", "")
            expected = f"bytes {start}-{end}/{self.size}"
            if content_range != expected:
                raise OSError(f"unexpected Content-Range: {content_range!r}; expected {expected!r}")
            data = response.read()
        if len(data) != end_position - start:
            raise OSError("short response for ZIP range")
        self.position = end_position
        self.bytes_received += len(data)
        self.requests += 1
        return data


def inspect_remote_archive(
    bsd35k_metadata_zip: Path,
    bsd10k_metadata_zip: Path,
    *,
    url: str = BSD35K_AUDIO_URL,
    size: int = BSD35K_AUDIO_BYTES,
) -> dict[str, object]:
    rows35, _ = _read_pinned_csv(
        bsd35k_metadata_zip,
        BSD35K_METADATA_MEMBER,
        BSD35K_METADATA_SHA256,
        BSD35K_METADATA_MD5,
        33_829,
    )
    rows10, _ = _read_pinned_csv(
        bsd10k_metadata_zip,
        BSD10K_METADATA_MEMBER,
        BSD10K_METADATA_SHA256,
        BSD10K_METADATA_MD5,
        10_956,
    )
    audit = audit_metadata(rows35, rows10)
    candidate_ids = {row["sound_id"] for row in candidate_train_rows(rows35, rows10)}

    remote = HTTPRangeReader(url, size)
    with zipfile.ZipFile(remote) as archive:
        infos = archive.infolist()
        audio_infos = [
            info
            for info in infos
            if info.filename.startswith("audio/") and info.filename.endswith(".wav")
        ]
        by_id = {Path(info.filename).stem: info for info in audio_infos}
        duplicates = len(by_id) != len(audio_infos)
        candidate_missing = candidate_ids - by_id.keys()
        candidate_extra = by_id.keys() - candidate_ids
        selected = [by_id[sound_id] for sound_id in sorted(candidate_ids & by_id.keys())]
        compression_counts = Counter(info.compress_type for info in audio_infos)
        selected_compressed_bytes = sum(info.compress_size for info in selected)
        selected_raw_bytes = sum(info.file_size for info in selected)
        audio_info = {
            "zip_entries_total": len(infos),
            "audio_wav_entries": len(audio_infos),
            "duplicate_audio_ids": duplicates,
            "candidate_ids": len(candidate_ids),
            "candidate_entries_found": len(selected),
            "candidate_entries_missing": len(candidate_missing),
            "non_candidate_audio_entries": len(candidate_extra),
            "selected_compression_methods": dict(sorted(compression_counts.items())),
            "selected_compressed_bytes": selected_compressed_bytes,
            "selected_uncompressed_bytes": selected_raw_bytes,
            "central_directory_bytes_fetched": remote.bytes_received,
            "range_requests": remote.requests,
        }

    return {
        "source_url": url,
        "archive_size_bytes": size,
        "archive_md5_publisher_pin": BSD35K_AUDIO_MD5,
        "metadata_audit_candidate_examples": audit[
            "train_only_candidate_after_dev_identity_exclusion"
        ]["examples"],
        "audio_archive_inventory": audio_info,
        "candidate_sound_id_set_sha256": hashlib.sha256(
            "\n".join(sorted(candidate_ids)).encode()
        ).hexdigest(),
        "audio_payload_bytes_accessed": 0,
        "non_allowlisted_audio_payload_bytes_accessed": 0,
        "dcase_evaluation_media_or_labels_accessed": False,
        "model_or_gpu_used": False,
        "status": "PASS" if not duplicates and not candidate_missing else "FAIL_CLOSED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bsd35k_metadata_zip", type=Path)
    parser.add_argument("bsd10k_metadata_zip", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect_remote_archive(args.bsd35k_metadata_zip, args.bsd10k_metadata_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
