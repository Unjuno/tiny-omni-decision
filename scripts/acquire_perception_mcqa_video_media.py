"""Freeze and acquire the pinned Perception Test MCQA video-only corpus."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

from scripts.audit_perception_mcqa_data_quality import (
    TRAIN_SHA256,
    VALID_SHA256,
    _load_pinned_split,
    collect_prior_exposure_ids,
)

SOURCE_REVISION = "3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf"
SOURCE_BASE_URL = "https://storage.googleapis.com/dm-perception-test/zip_data/"
ARCHIVE_PINS = {
    "train": {
        "name": "train_videos.zip",
        "bytes": 28_404_087_974,
        "etag": '"-CJXz5tD4nP8CEAE="',
    },
    "valid": {
        "name": "valid_videos.zip",
        "bytes": 75_375_143_328,
        "etag": '"-CO3u6PLynf8CEAE="',
    },
}
VIDEO_ID_RE = re.compile(r"^video_\d+$")
MIN_FREE_RESERVE_BYTES = 20 * 1024**3
RANGE_BUFFER_BYTES = 8 * 1024**2
SUPPORTED_ZIP_COMPRESSIONS = {
    zipfile.ZIP_STORED,
    zipfile.ZIP_DEFLATED,
    zipfile.ZIP_BZIP2,
}


class ArchiveIntegrityError(RuntimeError):
    """The remote ZIP response or selected member did not match its pin."""


def sha256_ids(ids: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def fixed_selection(
    train_ids: set[str], valid_ids: set[str], exposed_valid_ids: set[str]
) -> dict[str, list[str]]:
    if train_ids & valid_ids:
        raise ValueError("official train and validation IDs overlap")
    if not exposed_valid_ids <= valid_ids:
        raise ValueError("exposure inventory contains IDs outside official validation")
    if not all(VIDEO_ID_RE.fullmatch(video_id) for video_id in train_ids | valid_ids):
        raise ValueError("unexpected video ID format")
    return {
        "train": sorted(train_ids),
        "validation": sorted(valid_ids - exposed_valid_ids),
    }


def _hash_crc_file(path: Path) -> dict[str, int | str]:
    digest = hashlib.sha256()
    crc = 0
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            size += len(block)
            crc = zlib.crc32(block, crc)
            digest.update(block)
    return {"bytes": size, "crc32": f"{crc & 0xFFFFFFFF:08x}", "sha256": digest.hexdigest()}


def _existing_perception_media(artifact_roots: list[Path]) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for artifact_root in artifact_roots:
        for top in artifact_root.iterdir():
            if not top.is_dir() or not top.name.lower().startswith("perception-"):
                continue
            for current, dirs, files in os.walk(top):
                dirs[:] = [
                    name
                    for name in dirs
                    if name.lower()
                    not in {"env", ".venv", "site-packages", "__pycache__", "node_modules"}
                ]
                for filename in files:
                    match = re.fullmatch(r"(video_\d+)\.mp4", filename, flags=re.IGNORECASE)
                    if match:
                        found.setdefault(match.group(1), []).append(Path(current) / filename)
    for candidates in found.values():
        candidates.sort(key=lambda path: str(path).casefold())
    return found


class StrictRangeFile(io.RawIOBase):
    """Seekable remote ZIP reader enforcing the published size and strong ETag."""

    def __init__(self, *, url: str, size: int, etag: str) -> None:
        self.url = url
        self.size = size
        self.etag = etag
        self.position = 0
        self.buffer_start = 0
        self.buffer = b""
        self.range_bytes_read = 0
        self.responses = 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as response:
            if (
                int(response.headers.get("Content-Length", -1)) != size
                or response.headers.get("ETag") != etag
            ):
                raise ArchiveIntegrityError("archive HEAD differs from pinned size/ETag")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self.position + offset
        elif whence == os.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError("invalid seek mode")
        if not 0 <= position <= self.size:
            raise ValueError("seek outside pinned archive")
        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size or size == 0:
            return b""
        if size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        end = self.position + size
        cached_end = self.buffer_start + len(self.buffer)
        if self.buffer_start <= self.position and end <= cached_end:
            start = self.position - self.buffer_start
            self.position = end
            return self.buffer[start : start + size]

        request_size = min(max(size, RANGE_BUFFER_BYTES), self.size - self.position)
        request_end = self.position + request_size - 1
        headers = {
            "Range": f"bytes={self.position}-{request_end}",
            "If-Match": self.etag,
            "Accept-Encoding": "identity",
            "User-Agent": "tiny-omni-decision-perception-mcqa/1",
        }
        request = urllib.request.Request(self.url, headers=headers)
        with urllib.request.urlopen(request, timeout=120) as response:
            expected_range = f"bytes {self.position}-{request_end}/{self.size}"
            if (
                response.status != 206
                or response.headers.get("Content-Range") != expected_range
                or response.headers.get("ETag") != self.etag
            ):
                raise ArchiveIntegrityError("range response differs from pinned request")
            payload = response.read()
        if len(payload) != request_size:
            raise ArchiveIntegrityError("short range response")
        self.responses += 1
        self.range_bytes_read += len(payload)
        self.buffer_start = self.position
        self.buffer = payload
        self.position = end
        return payload[:size]


def _remote_infos(split: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    pin = ARCHIVE_PINS[split]
    reader = StrictRangeFile(url=SOURCE_BASE_URL + pin["name"], size=pin["bytes"], etag=pin["etag"])
    with zipfile.ZipFile(reader) as archive:
        infos = {
            info.filename: {
                "member": info.filename,
                "header_offset": info.header_offset,
                "compressed_bytes": info.compress_size,
                "uncompressed_bytes": info.file_size,
                "crc32": f"{info.CRC:08x}",
                "compress_type": info.compress_type,
                "encrypted": bool(info.flag_bits & 1),
            }
            for info in archive.infolist()
        }
    return infos, {
        **pin,
        "range_bytes_read": reader.range_bytes_read,
        "range_responses": reader.responses,
    }


def smoke_one_member(*, split: str, video_id: str, output_root: Path) -> dict[str, Any]:
    """Extract and verify one pinned video member before full acquisition."""
    archive_split = "valid" if split == "validation" else split
    if archive_split not in ARCHIVE_PINS or not VIDEO_ID_RE.fullmatch(video_id):
        raise ValueError("invalid split or video ID")
    output_root.mkdir(parents=True, exist_ok=False)
    pin = ARCHIVE_PINS[archive_split]
    reader = StrictRangeFile(url=SOURCE_BASE_URL + pin["name"], size=pin["bytes"], etag=pin["etag"])
    member = f"videos/{video_id}.mp4"
    destination = output_root / f"{split}-{video_id}.mp4"
    digest = hashlib.sha256()
    crc = 0
    size = 0
    with zipfile.ZipFile(reader) as archive:
        info = archive.getinfo(member)
        if info.compress_type not in SUPPORTED_ZIP_COMPRESSIONS or info.flag_bits & 1:
            raise ArchiveIntegrityError("smoke member uses unsupported ZIP encoding")
        with archive.open(info) as source, destination.open("xb") as target:
            while block := source.read(1 << 20):
                target.write(block)
                digest.update(block)
                crc = zlib.crc32(block, crc)
                size += len(block)
    if size != info.file_size or (crc & 0xFFFFFFFF) != info.CRC:
        raise ArchiveIntegrityError("smoke extraction size/CRC mismatch")
    return {
        "split": split,
        "video_id": video_id,
        "archive_member": member,
        "archive_etag": pin["etag"],
        "bytes": size,
        "crc32": f"{crc & 0xFFFFFFFF:08x}",
        "sha256": digest.hexdigest(),
        "range_bytes_read": reader.range_bytes_read,
        "range_responses": reader.responses,
        "output_path": str(destination),
    }


def _load_annotations(source_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    train = _load_pinned_split(source_root, "train", TRAIN_SHA256)
    valid = _load_pinned_split(source_root, "valid", VALID_SHA256)
    if len(train) != 1955 or len(valid) != 5260:
        raise ValueError("pinned source split counts changed")
    return train, valid


def _resolve_existing(candidates: list[Path], expected: dict[str, Any]) -> dict[str, Any] | None:
    for path in candidates:
        actual = _hash_crc_file(path)
        if (
            actual["bytes"] == expected["uncompressed_bytes"]
            and actual["crc32"] == expected["crc32"]
        ):
            return {"path": str(path), **actual}
    return None


def build_plan(
    *,
    train: dict[str, Any],
    valid: dict[str, Any],
    exposed_valid_ids: set[str],
    train_infos: dict[str, dict[str, Any]],
    valid_infos: dict[str, dict[str, Any]],
    local_media: dict[str, list[Path]],
    progress_every: int = 250,
) -> dict[str, Any]:
    selected = fixed_selection(set(train), set(valid), exposed_valid_ids)
    files = []
    verified_count = 0
    for split in ("train", "validation"):
        archive_split = "valid" if split == "validation" else "train"
        infos = valid_infos if split == "validation" else train_infos
        for video_id in selected[split]:
            member = f"videos/{video_id}.mp4"
            if member not in infos:
                raise ArchiveIntegrityError(f"selected member missing: {member}")
            expected = infos[member]
            if expected["compress_type"] not in SUPPORTED_ZIP_COMPRESSIONS or expected["encrypted"]:
                raise ArchiveIntegrityError(f"unsupported ZIP member: {member}")
            existing = _resolve_existing(local_media.get(video_id, []), expected)
            files.append(
                {
                    "split": split,
                    "video_id": video_id,
                    "archive_split": archive_split,
                    "archive_member": member,
                    "header_offset": expected["header_offset"],
                    "compressed_bytes": expected["compressed_bytes"],
                    "uncompressed_bytes": expected["uncompressed_bytes"],
                    "crc32": expected["crc32"],
                    "compress_type": expected["compress_type"],
                    "reused_path": existing["path"] if existing else None,
                    "reused_sha256": existing["sha256"] if existing else None,
                }
            )
            verified_count += 1
            if progress_every and verified_count % progress_every == 0:
                total_selected = sum(map(len, selected.values()))
                print(
                    f"planned media members {verified_count} / {total_selected}",
                    flush=True,
                )

    missing = [row for row in files if row["reused_path"] is None]
    reused = [row for row in files if row["reused_path"] is not None]
    archives = {}
    for split in ("train", "validation"):
        rows = [row for row in missing if row["split"] == split]
        archives[split] = {
            "download_members": len(rows),
            "selected_compressed_bytes": sum(row["compressed_bytes"] for row in rows),
            "selected_uncompressed_bytes": sum(row["uncompressed_bytes"] for row in rows),
        }
    return {
        "format": "perception_test_mcqa_video_media_plan_v1",
        "source_revision": SOURCE_REVISION,
        "dataset_use": "video-plus-text MCQA; audio bytes are not acquired or used",
        "video_ids": {
            split: {
                "count": len(ids),
                "sha256_sorted": sha256_ids(set(ids)),
            }
            for split, ids in selected.items()
        },
        "source_counts": {
            "official_train_video_ids": len(train),
            "official_validation_video_ids": len(valid),
            "exact_prior_validation_exposure_ids": len(exposed_valid_ids),
            "remaining_validation_ids": len(selected["validation"]),
        },
        "reuse": {
            "verified_local_train_videos": len([row for row in reused if row["split"] == "train"]),
            "verified_local_validation_videos": len(
                [row for row in reused if row["split"] == "validation"]
            ),
            "verified_local_media_bytes": sum(row["uncompressed_bytes"] for row in reused),
            "rule": (
                "reuse only after size, CRC32, and SHA-256 are recorded; mismatches "
                "are reacquired from the pinned ZIP"
            ),
        },
        "missing_media": archives,
        "files": files,
    }


def preflight(
    *,
    source_root: Path,
    artifact_roots: list[Path],
    output_root: Path,
    reserve_bytes: int = MIN_FREE_RESERVE_BYTES,
) -> dict[str, Any]:
    if output_root.exists():
        raise FileExistsError(f"fresh output root required: {output_root}")
    train, valid = _load_annotations(source_root)
    exposed: set[str] = set()
    exposure_scans = []
    for root in artifact_roots:
        ids, counts = collect_prior_exposure_ids(root)
        exposed.update(ids & set(valid))
        exposure_scans.append({"root": str(root), **counts})
    train_infos, train_pin = _remote_infos("train")
    valid_infos, valid_pin = _remote_infos("valid")
    local_media = _existing_perception_media(artifact_roots)
    plan = build_plan(
        train=train,
        valid=valid,
        exposed_valid_ids=exposed,
        train_infos=train_infos,
        valid_infos=valid_infos,
        local_media=local_media,
    )
    plan["source_hashes"] = {
        "train_annotations_sha256": TRAIN_SHA256,
        "valid_annotations_sha256": VALID_SHA256,
    }
    plan["acquisition_script_sha256"] = _file_sha256(Path(__file__))
    plan["archive_pins"] = {"train": train_pin, "validation": valid_pin}
    plan["exposure_scans"] = exposure_scans
    extra_bytes = sum(
        split["selected_uncompressed_bytes"] for split in plan["missing_media"].values()
    )
    free_bytes = shutil.disk_usage(output_root.parent).free
    plan["storage"] = {
        "free_bytes_before_acquisition": free_bytes,
        "additional_uncompressed_bytes": extra_bytes,
        "reserved_free_bytes": reserve_bytes,
        "can_acquire_without_crossing_reserve": free_bytes >= extra_bytes + reserve_bytes,
    }
    if not plan["storage"]["can_acquire_without_crossing_reserve"]:
        plan["status"] = "BLOCKED_STORAGE"
    else:
        plan["status"] = "PREFLIGHT_PASS"
    return plan


def _canonical_hash(value: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_preflight(plan: dict[str, Any], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=False)
    frozen = dict(plan)
    frozen["plan_sha256"] = _canonical_hash(plan)
    (output_root / "media_plan.json").write_text(
        json.dumps(frozen, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "status": plan["status"],
        "plan_sha256": frozen["plan_sha256"],
        "source_revision": SOURCE_REVISION,
        "selected_video_ids": {key: value["count"] for key, value in plan["video_ids"].items()},
        "verified_local_train_videos": plan["reuse"]["verified_local_train_videos"],
        "missing_media": plan["missing_media"],
        "storage": plan["storage"],
    }
    (output_root / "preflight.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _validate_plan(plan_path: Path) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    expected = plan.pop("plan_sha256")
    if _canonical_hash(plan) != expected:
        raise ValueError("media plan hash mismatch")
    plan["plan_sha256"] = expected
    if plan.get("status") != "PREFLIGHT_PASS":
        raise ValueError("only a passing frozen media plan may be acquired")
    return plan


def acquire(plan_path: Path, output_root: Path) -> dict[str, Any]:
    plan = _validate_plan(plan_path)
    if (output_root / "acquisition_manifest.json").exists():
        raise FileExistsError("refusing to overwrite a completed acquisition manifest")
    media_root = output_root / "media"
    media_root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output_root).free < (
        sum(split["selected_uncompressed_bytes"] for split in plan["missing_media"].values())
        + MIN_FREE_RESERVE_BYTES
    ):
        raise OSError("insufficient free space for frozen media plan and 20 GiB reserve")

    reused_files = []
    acquired_files = []
    archive_read_stats = {}
    started = time.perf_counter()
    for row in plan["files"]:
        if row["reused_path"]:
            actual = _hash_crc_file(Path(row["reused_path"]))
            if (
                actual["bytes"] != row["uncompressed_bytes"]
                or actual["crc32"] != row["crc32"]
                or actual["sha256"] != row["reused_sha256"]
            ):
                raise ArchiveIntegrityError("previously verified local media changed")
            reused_files.append(
                {
                    "split": row["split"],
                    "video_id": row["video_id"],
                    "path": row["reused_path"],
                    **actual,
                    "source": "reused_after_crc_sha_recheck",
                }
            )

    progress_path = output_root / "acquisition_progress.jsonl"
    verified: dict[tuple[str, str], dict[str, Any]] = {}
    if progress_path.exists():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record.pop("plan_sha256") != plan["plan_sha256"]:
                    raise ValueError("progress file belongs to a different plan")
                verified[(record["split"], record["video_id"])] = record

    for split in ("train", "validation"):
        rows = [
            row for row in plan["files"] if row["split"] == split and row["reused_path"] is None
        ]
        if not rows:
            continue
        archive_split = "valid" if split == "validation" else "train"
        pin = ARCHIVE_PINS[archive_split]
        reader = StrictRangeFile(
            url=SOURCE_BASE_URL + pin["name"], size=pin["bytes"], etag=pin["etag"]
        )
        with zipfile.ZipFile(reader) as archive:
            selected = []
            for row in rows:
                info = archive.getinfo(row["archive_member"])
                if (
                    info.header_offset != row["header_offset"]
                    or info.compress_size != row["compressed_bytes"]
                    or info.file_size != row["uncompressed_bytes"]
                    or f"{info.CRC:08x}" != row["crc32"]
                    or info.compress_type != row["compress_type"]
                    or info.compress_type not in SUPPORTED_ZIP_COMPRESSIONS
                    or info.flag_bits & 1
                ):
                    raise ArchiveIntegrityError("selected ZIP member changed since preflight")
                selected.append((info.header_offset, row, info))
            for _, row, info in sorted(selected, key=lambda entry: entry[0]):
                key = (row["split"], row["video_id"])
                destination = media_root / split / f"{row['video_id']}.mp4"
                if key in verified:
                    receipt = verified[key]
                    actual = _hash_crc_file(Path(receipt["path"]))
                    if (
                        actual["sha256"] != receipt["sha256"]
                        or actual["bytes"] != row["uncompressed_bytes"]
                        or actual["crc32"] != row["crc32"]
                    ):
                        raise ArchiveIntegrityError("resumed media hash mismatch")
                    acquired_files.append(receipt)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    actual = _hash_crc_file(destination)
                    if (
                        actual["bytes"] != row["uncompressed_bytes"]
                        or actual["crc32"] != row["crc32"]
                    ):
                        raise ArchiveIntegrityError(
                            "unreceipted existing output media differs from the pinned member"
                        )
                    receipt = {
                        "split": split,
                        "video_id": row["video_id"],
                        "path": str(destination),
                        **actual,
                        "source": "recovered_after_archive_crc_check",
                        "plan_sha256": plan["plan_sha256"],
                    }
                    with progress_path.open("a", encoding="utf-8") as progress:
                        progress.write(json.dumps(receipt, sort_keys=True) + "\n")
                        progress.flush()
                        os.fsync(progress.fileno())
                    verified[key] = receipt
                    acquired_files.append(receipt)
                    continue
                partial = destination.with_suffix(destination.suffix + ".partial")
                partial_size = partial.stat().st_size if partial.exists() else 0
                if partial_size > row["uncompressed_bytes"]:
                    raise ArchiveIntegrityError("partial file exceeds expected member size")
                expected_prefix_sha256 = _hash_crc_file(partial)["sha256"] if partial_size else None
                digest = hashlib.sha256()
                crc = 0
                written = 0
                with (
                    archive.open(info) as source,
                    partial.open("ab" if partial_size else "wb") as target,
                ):
                    prefix_digest = hashlib.sha256()
                    while block := source.read(1 << 20):
                        digest.update(block)
                        crc = zlib.crc32(block, crc)
                        if written < partial_size:
                            prefix_end = min(len(block), partial_size - written)
                            prefix_digest.update(block[:prefix_end])
                            if prefix_end < len(block):
                                target.write(block[prefix_end:])
                        else:
                            target.write(block)
                        written += len(block)
                if (
                    written != row["uncompressed_bytes"]
                    or f"{crc & 0xFFFFFFFF:08x}" != row["crc32"]
                ):
                    raise ArchiveIntegrityError("extracted member size/CRC mismatch")
                if partial_size and prefix_digest.hexdigest() != expected_prefix_sha256:
                    raise ArchiveIntegrityError("partial prefix differs from pinned archive member")
                if partial.stat().st_size != written:
                    raise ArchiveIntegrityError("written media length mismatch")
                partial.replace(destination)
                receipt = {
                    "split": split,
                    "video_id": row["video_id"],
                    "path": str(destination),
                    "bytes": written,
                    "crc32": f"{crc & 0xFFFFFFFF:08x}",
                    "sha256": digest.hexdigest(),
                    "source": "pinned_archive_extraction",
                    "plan_sha256": plan["plan_sha256"],
                }
                with progress_path.open("a", encoding="utf-8") as progress:
                    progress.write(json.dumps(receipt, sort_keys=True) + "\n")
                    progress.flush()
                    os.fsync(progress.fileno())
                verified[key] = receipt
                acquired_files.append(receipt)
                if len(acquired_files) % 32 == 0:
                    print(
                        f"acquired {len(acquired_files)} media members; "
                        f"range bytes read={reader.range_bytes_read}",
                        flush=True,
                    )
        archive_read_stats[split] = {
            "range_bytes_read": reader.range_bytes_read,
            "range_responses": reader.responses,
        }
    all_files = reused_files + acquired_files
    if len(all_files) != len(plan["files"]):
        raise ArchiveIntegrityError("acquired/reused media count differs from plan")
    by_split = {
        split: {item["sha256"] for item in all_files if item["split"] == split}
        for split in ("train", "validation")
    }
    if by_split["train"] & by_split["validation"]:
        raise ArchiveIntegrityError("exact media SHA-256 overlap across train/validation")
    result = {
        "status": "PASS_MEDIA_ACQUISITION",
        "plan_sha256": plan["plan_sha256"],
        "source_revision": SOURCE_REVISION,
        "counts": {
            split: sum(item["split"] == split for item in all_files)
            for split in ("train", "validation")
        },
        "train_validation_exact_media_sha256_overlap": 0,
        "archive_read_stats": archive_read_stats,
        "elapsed_seconds": time.perf_counter() - started,
        "files": sorted(all_files, key=lambda item: (item["split"], item["video_id"])),
    }
    _atomic_json(output_root / "acquisition_manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("preflight", "smoke", "acquire"), required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--artifact-root", action="append", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"))
    parser.add_argument("--video-id")
    args = parser.parse_args()
    if args.action == "smoke":
        if not args.split or not args.video_id:
            parser.error("--split and --video-id are required for smoke")
        result = smoke_one_member(
            split=args.split, video_id=args.video_id, output_root=args.output_root
        )
        print(json.dumps(result))
    elif args.action == "preflight":
        plan = preflight(
            source_root=args.source_root,
            artifact_roots=args.artifact_root,
            output_root=args.output_root,
        )
        write_preflight(plan, args.output_root)
        print(
            json.dumps(
                {
                    "status": plan["status"],
                    "video_ids": {k: v["count"] for k, v in plan["video_ids"].items()},
                    "reuse": plan["reuse"],
                    "missing_media": plan["missing_media"],
                    "storage": plan["storage"],
                }
            )
        )
    else:
        result = acquire(args.output_root / "media_plan.json", args.output_root)
        print(json.dumps({key: value for key, value in result.items() if key != "files"}))


if __name__ == "__main__":
    main()
