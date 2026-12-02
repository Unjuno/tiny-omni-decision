"""Selectively extract license-approved BSD35k-CS audio via Zenodo HTTP Range."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import shutil
import struct
import time
import urllib.error
import urllib.request
import wave
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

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
        candidate_train_rows,
    )
    from scripts.pretrained_reuse.inspect_bsd35kcs_remote_audio_zip import (
        BSD35K_AUDIO_BYTES,
        BSD35K_AUDIO_MD5,
        BSD35K_AUDIO_URL,
        HTTPRangeReader,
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
        candidate_train_rows,
    )
    from inspect_bsd35kcs_remote_audio_zip import (
        BSD35K_AUDIO_BYTES,
        BSD35K_AUDIO_MD5,
        BSD35K_AUDIO_URL,
        HTTPRangeReader,
    )

# Keep multipart Range requests small; larger batches stalled against the
# official Zenodo endpoint during the full-corpus acquisition attempt.
BATCH_SIZE = 8
RANGE_RETRY_DELAY_SECONDS = 5
ATTRIBUTION_URL = "https://freesound.org/s/{sound_id}/"
LICENSE_LABELS = ("CC0-1.0", "CC-BY-4.0")
MINIMUM_FREE_SPACE_BYTES = 1_000_000_000
MULTIPART_BOUNDARY = b"--EOSMULTIPARTBOUNDARY"


def parse_multipart_ranges(
    body: bytes, expected_ranges: list[tuple[int, int]], *, total_size: int
) -> dict[tuple[int, int], bytes]:
    """Parse Zenodo's multipart Range body by explicit Content-Range lengths."""
    cursor = body.find(MULTIPART_BOUNDARY)
    if cursor < 0 or body[:cursor].strip():
        raise ValueError("multipart response has no expected boundary")
    parts: dict[tuple[int, int], bytes] = {}
    for _ in expected_ranges:
        if body[cursor : cursor + len(MULTIPART_BOUNDARY)] != MULTIPART_BOUNDARY:
            raise ValueError("multipart response ended before all requested ranges")
        cursor += len(MULTIPART_BOUNDARY)
        if body[cursor : cursor + 2] == b"--":
            raise ValueError("multipart response closed before all requested ranges")
        if body[cursor : cursor + 2] == b"\r\n":
            cursor += 2
        elif body[cursor : cursor + 1] == b"\n":
            cursor += 1

        # Zenodo's multipart response has used both the conventional blank
        # line after Content-Range and a single line ending before binary data.
        # Parse the ASCII header one line at a time so payload bytes can never
        # be mistaken for part of a header when that empty line is absent.
        range_header: str | None = None
        header_limit = min(len(body), cursor + 8192)
        while cursor < header_limit:
            line_end = body.find(b"\n", cursor, header_limit)
            if line_end < 0:
                raise ValueError("multipart part has no complete header line")
            line_bytes = body[cursor:line_end]
            if line_bytes.endswith(b"\r"):
                line_bytes = line_bytes[:-1]
            line = line_bytes.decode("ascii", errors="strict")
            cursor = line_end + 1
            if line.lower().startswith("content-range:"):
                range_header = line.split(":", 1)[1].strip()
                break
            if not line and range_header is None:
                continue
        if range_header is None or not range_header.startswith("bytes "):
            raise ValueError("multipart part has no Content-Range header")
        # Consume the optional empty line, if present. In the observed
        # single-line variant, cursor already points at the first payload byte.
        if body[cursor : cursor + 2] == b"\r\n":
            cursor += 2
        elif body[cursor : cursor + 1] == b"\n":
            cursor += 1
        span, reported_total = range_header[6:].split("/", 1)
        start_text, end_text = span.split("-", 1)
        start, end = int(start_text), int(end_text)
        if int(reported_total) != total_size or (start, end) not in expected_ranges:
            raise ValueError("multipart part does not match a requested source range")
        if (start, end) in parts:
            raise ValueError("duplicate multipart source range")
        data_start = cursor
        data_end = data_start + end - start + 1
        if data_end > len(body):
            raise ValueError("multipart part is truncated")
        parts[(start, end)] = body[data_start:data_end]
        cursor = data_end
        if body[cursor : cursor + 2] == b"\r\n":
            cursor += 2
        elif body[cursor : cursor + 1] == b"\n":
            cursor += 1
    if set(parts) != set(expected_ranges):
        raise ValueError("multipart response range set differs from the request")
    return parts


def fetch_ranges(
    url: str, ranges: list[tuple[int, int]], *, total_size: int, attempts: int = 5
) -> dict[tuple[int, int], bytes]:
    if not ranges:
        return {}
    if len(set(ranges)) != len(ranges) or any(start < 0 or end < start for start, end in ranges):
        raise ValueError("invalid or duplicate Range request")
    range_value = "bytes=" + ",".join(f"{start}-{end}" for start, end in ranges)
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers={"Range": range_value})
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                if response.status != 206:
                    raise OSError(f"server did not honor Range request (HTTP {response.status})")
                body = response.read()
                if len(ranges) == 1:
                    start, end = ranges[0]
                    expected_header = f"bytes {start}-{end}/{total_size}"
                    if response.headers.get("Content-Range") != expected_header:
                        raise OSError("single-range response has unexpected Content-Range")
                    parts = {ranges[0]: body}
                else:
                    parts = parse_multipart_ranges(body, ranges, total_size=total_size)
                if any(len(parts[item]) != item[1] - item[0] + 1 for item in ranges):
                    raise OSError("short HTTP Range payload")
                return parts
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt + 1 == attempts:
                raise
            retry_after = exc.headers.get("Retry-After", "5")
            try:
                delay = max(1, min(int(retry_after), 60))
            except ValueError:
                delay = 5
            time.sleep(delay)
        except (
            http.client.HTTPException,
            TimeoutError,
            ConnectionError,
            urllib.error.URLError,
        ):
            if attempt + 1 == attempts:
                raise
            time.sleep(min(RANGE_RETRY_DELAY_SECONDS * (2**attempt), 60))
    raise AssertionError("unreachable retry loop")


def _filename_bytes(info: zipfile.ZipInfo) -> bytes:
    encoding = "utf-8" if info.flag_bits & 0x800 else "cp437"
    return info.filename.encode(encoding)


def _data_start(info: zipfile.ZipInfo, header_and_name: bytes) -> int:
    if len(header_and_name) < 30:
        raise ValueError("local ZIP header is truncated")
    (
        signature,
        _version,
        flags,
        method,
        _mtime,
        _mdate,
        _crc,
        _compressed_size,
        _file_size,
        filename_length,
        extra_length,
    ) = struct.unpack("<IHHHHHIIIHH", header_and_name[:30])
    if signature != 0x04034B50:
        raise ValueError(f"invalid local file-header signature for {info.filename}")
    if flags & 0x0001:
        raise ValueError(f"encrypted ZIP entry is not accepted: {info.filename}")
    if method != info.compress_type:
        raise ValueError(f"local/central compression mismatch for {info.filename}")
    name_end = 30 + filename_length
    if name_end > len(header_and_name):
        raise ValueError("local filename bytes are truncated")
    encoding = "utf-8" if flags & 0x800 else "cp437"
    local_name = header_and_name[30:name_end].decode(encoding)
    if local_name != info.filename or filename_length != len(_filename_bytes(info)):
        raise ValueError(f"local/central filename mismatch for {info.filename}")
    return info.header_offset + 30 + filename_length + extra_length


def _unpack_audio(info: zipfile.ZipInfo, compressed: bytes) -> bytes:
    if info.compress_type == zipfile.ZIP_DEFLATED:
        decoder = zlib.decompressobj(-15)
        output = decoder.decompress(compressed) + decoder.flush()
        if not decoder.eof or decoder.unused_data:
            raise ValueError(f"deflate stream integrity failure for {info.filename}")
    elif info.compress_type == zipfile.ZIP_STORED:
        output = compressed
    else:
        raise ValueError(f"unsupported ZIP compression method {info.compress_type}")
    if len(compressed) != info.compress_size or len(output) != info.file_size:
        raise ValueError(f"ZIP entry size mismatch for {info.filename}")
    if zlib.crc32(output) & 0xFFFFFFFF != info.CRC:
        raise ValueError(f"ZIP entry CRC mismatch for {info.filename}")
    return output


def _validate_wav(data: bytes, *, allow_overlong: bool = False) -> dict[str, int | float]:
    with wave.open(io.BytesIO(data), "rb") as audio:
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        sample_rate = audio.getframerate()
        frame_count = audio.getnframes()
        if channels != 1 or sample_width != 2 or sample_rate != 44_100 or frame_count <= 0:
            raise ValueError("audio is not nonempty mono 44.1 kHz 16-bit PCM WAV")
        if frame_count > 30 * sample_rate + 1 and not allow_overlong:
            raise ValueError("audio duration exceeds the publisher's 30-second cap")
        samples = audio.readframes(frame_count)
        if len(samples) != frame_count * sample_width * channels:
            raise ValueError("WAV PCM frame payload is truncated")
    return {
        "channels": channels,
        "sample_width_bytes": sample_width,
        "sample_rate": sample_rate,
        "frames": frame_count,
        "duration_seconds": frame_count / sample_rate,
    }


def _verify_partial_resume(
    partial_dir: Path,
    selected_rows: list[dict[str, str]],
    *,
    url: str,
    archive_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate a deterministic prefix without changing the source attempt."""
    run_path = partial_dir / "run-metadata.json"
    manifest_path = partial_dir / "media-manifest.jsonl"
    exclusion_path = partial_dir / "duration-exclusions.jsonl"
    if not run_path.is_file() or not manifest_path.is_file():
        raise ValueError("resume source lacks run metadata or media manifest")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    selected_ids = [row["sound_id"] for row in selected_rows]
    selected_ids_sha256 = hashlib.sha256("\n".join(sorted(selected_ids)).encode()).hexdigest()
    if run.get("status") != "IN_PROGRESS":
        raise ValueError("resume source must be an incomplete acquisition")
    if (
        run.get("source_url") != url
        or run.get("archive_size_bytes") != archive_size
        or run.get("archive_md5_publisher_pin") != BSD35K_AUDIO_MD5
        or run.get("selected_examples") != len(selected_rows)
        or run.get("selected_ids_sha256") != selected_ids_sha256
        or Path(str(run.get("output_dir", ""))).resolve() != partial_dir.resolve()
        or run.get("non_allowlisted_audio_payload_accessed") is not False
        or run.get("dcase_evaluation_media_or_labels_accessed") is not False
        or run.get("model_or_gpu_used") is not False
    ):
        raise ValueError("resume source does not match the pinned eligible acquisition")

    raw_manifest = manifest_path.read_bytes()
    if raw_manifest and not raw_manifest.endswith(b"\n"):
        raise ValueError("resume manifest ends with an incomplete JSONL record")
    records = [json.loads(line) for line in raw_manifest.splitlines() if line.strip()]
    raw_exclusions = exclusion_path.read_bytes() if exclusion_path.is_file() else b""
    if raw_exclusions and not raw_exclusions.endswith(b"\n"):
        raise ValueError("resume exclusion manifest ends with an incomplete JSONL record")
    exclusion_hash = hashlib.sha256(raw_exclusions).hexdigest()
    if run.get("duration_exclusions_sha256") not in {None, exclusion_hash}:
        raise ValueError("resume exclusion manifest SHA-256 differs from run metadata")
    if run.get("media_manifest_sha256") not in {
        None,
        hashlib.sha256(raw_manifest).hexdigest(),
    }:
        raise ValueError("resume media manifest SHA-256 differs from run metadata")
    exclusions = [json.loads(line) for line in raw_exclusions.splitlines() if line.strip()]
    if exclusions and run.get("duration_exclusions_sha256") != exclusion_hash:
        raise ValueError("resume exclusions are missing a matching manifest hash")
    if not records and not exclusions:
        raise ValueError("resume source must contain a nonempty incomplete prefix")
    processed = {str(record.get("sound_id", "")): ("audio", record) for record in records}
    for record in exclusions:
        sound_id = str(record.get("sound_id", ""))
        if not sound_id or sound_id in processed:
            raise ValueError("resume records contain a missing or duplicate sound ID")
        processed[sound_id] = ("excluded", record)
    selected_prefix = selected_rows[: len(processed)]
    selected_order = {row["sound_id"]: index for index, row in enumerate(selected_rows)}
    processed_ids = [
        str(record.get("sound_id", ""))
        for record in sorted(
            [*records, *exclusions],
            key=lambda item: selected_order.get(str(item.get("sound_id", "")), -1),
        )
    ]
    if [row["sound_id"] for row in selected_prefix] != processed_ids:
        raise ValueError("resume records are not a contiguous deterministic selected-ID prefix")
    expected_by_id = {row["sound_id"]: row for row in selected_prefix}

    expected_paths: set[str] = set()
    for record in records:
        sound_id = str(record["sound_id"])
        expected = expected_by_id[sound_id]
        if (
            record.get("class") != expected["class"]
            or record.get("license") != expected["license_id"]
            or record.get("uploader") != expected["uploader"]
            or record.get("license") not in LICENSE_LABELS
        ):
            raise ValueError(f"resume metadata mismatch for sound ID {sound_id}")
        relative = Path(str(record.get("relative_path", "")))
        if relative != Path("audio") / f"{sound_id}.wav":
            raise ValueError(f"unexpected resume media path for sound ID {sound_id}")
        expected_paths.add(relative.as_posix())
        media_path = (partial_dir / relative).resolve()
        if not media_path.is_relative_to(partial_dir.resolve()) or not media_path.is_file():
            raise ValueError(f"missing or out-of-root resume media for sound ID {sound_id}")
        data = media_path.read_bytes()
        if len(data) != record.get("file_bytes"):
            raise ValueError(f"resume file size mismatch for sound ID {sound_id}")
        if hashlib.sha256(data).hexdigest() != record.get("file_sha256"):
            raise ValueError(f"resume file SHA-256 mismatch for sound ID {sound_id}")
        if _validate_wav(data) != record.get("audio_shape"):
            raise ValueError(f"resume WAV metadata mismatch for sound ID {sound_id}")

    for record in exclusions:
        sound_id = str(record["sound_id"])
        expected = expected_by_id.get(sound_id)
        if expected is None or record.get("exclusion_reason") != "duration_exceeds_30_seconds":
            raise ValueError(f"resume exclusion is not an allowed duration exclusion: {sound_id}")
        for field, expected_field in (
            ("class", "class"),
            ("license", "license_id"),
            ("uploader", "uploader"),
        ):
            if record.get(field) != expected.get(expected_field):
                raise ValueError(f"resume exclusion {field} mismatch for sound ID {sound_id}")
        shape = record.get("audio_shape", {})
        if float(shape.get("duration_seconds", 0)) <= 30:
            raise ValueError(f"resume exclusion duration is not over the cap: {sound_id}")
        if int(record.get("file_bytes", 0)) <= 0 or len(str(record.get("file_sha256", ""))) != 64:
            raise ValueError(f"resume exclusion lacks payload integrity metadata: {sound_id}")

    audio_dir = partial_dir / "audio"
    actual_paths = {
        path.relative_to(partial_dir).as_posix() for path in audio_dir.iterdir() if path.is_file()
    }
    if actual_paths != expected_paths:
        raise ValueError("resume audio directory differs from the verified manifest prefix")
    return records, exclusions


def _choose_rows(rows: list[dict[str, str]], limit: int | None) -> list[dict[str, str]]:
    ordered = sorted(rows, key=lambda row: row["sound_id"])
    if limit is None or limit >= len(ordered):
        return ordered
    selected: list[dict[str, str]] = []
    for license_id in LICENSE_LABELS:
        match = next((row for row in ordered if row["license_id"] == license_id), None)
        if match is not None and match not in selected and len(selected) < limit:
            selected.append(match)
    for row in ordered:
        if len(selected) >= limit:
            break
        if row not in selected:
            selected.append(row)
    return selected


def _select_rows(
    rows: list[dict[str, str]], *, limit: int | None, include_ids: set[str] | None
) -> list[dict[str, str]]:
    if include_ids is None:
        return _choose_rows(rows, limit)
    if limit is not None:
        raise ValueError("--limit cannot be combined with an explicit ID selection")
    if not include_ids:
        raise ValueError("explicit ID selection must not be empty")
    by_id = {row["sound_id"]: row for row in rows}
    missing_or_ineligible = include_ids - by_id.keys()
    if missing_or_ineligible:
        raise ValueError(
            f"{len(missing_or_ineligible)} requested IDs are absent from the pinned eligible corpus"
        )
    return [by_id[sound_id] for sound_id in sorted(include_ids)]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def acquire(
    bsd35k_metadata_zip: Path,
    bsd10k_metadata_zip: Path,
    output_dir: Path,
    *,
    limit: int | None = None,
    batch_size: int = BATCH_SIZE,
    url: str = BSD35K_AUDIO_URL,
    archive_size: int = BSD35K_AUDIO_BYTES,
    resume_from: Path | None = None,
    include_ids: set[str] | None = None,
    requested_ids_file_sha256: str | None = None,
) -> dict[str, Any]:
    if batch_size < 1 or batch_size > 8:
        raise ValueError("batch size must be in 1..8")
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
    eligible_rows = candidate_train_rows(rows35, rows10)
    selected_rows = _select_rows(eligible_rows, limit=limit, include_ids=include_ids)
    if not selected_rows:
        raise ValueError("no eligible media selected")
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer")
    candidate_ids = {row["sound_id"] for row in selected_rows}

    resume_records, resume_exclusions = (
        _verify_partial_resume(
            resume_from,
            selected_rows,
            url=url,
            archive_size=archive_size,
        )
        if resume_from is not None
        else ([], [])
    )
    resume_processed = len(resume_records) + len(resume_exclusions)

    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output_dir}")
    if output_dir.drive.upper() != "D:":
        raise ValueError("licensed BSD35k-CS media must be written under D: only")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output_dir.parent).free
    # The final ZIP entries determine exact bytes; this conservative floor reserves room.
    required_reserve = MINIMUM_FREE_SPACE_BYTES
    if free < required_reserve:
        raise OSError(f"D: free space {free} is below the 1 GB safety reserve")

    remote = HTTPRangeReader(url, archive_size)
    with zipfile.ZipFile(remote) as archive:
        infos = archive.infolist()
        by_id: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            if info.filename.startswith("audio/") and info.filename.endswith(".wav"):
                sound_id = Path(info.filename).stem
                if sound_id in by_id:
                    raise ValueError(f"duplicate audio ID in official archive: {sound_id}")
                by_id[sound_id] = info
        missing = candidate_ids - by_id.keys()
        if missing:
            raise ValueError(f"{len(missing)} selected metadata IDs have no audio ZIP entry")
        selected = [(row, by_id[row["sound_id"]]) for row in selected_rows]
        if any(
            info.compress_type not in {zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED}
            for _, info in selected
        ):
            raise ValueError("selected entries contain an unsupported ZIP compression method")
        selected_bytes = sum(info.file_size for _, info in selected)
        if free < selected_bytes + required_reserve:
            raise OSError(
                f"D: free space {free} is below selected payload {selected_bytes} plus 1 GB reserve"
            )

        output_dir.mkdir(parents=True, exist_ok=False)
        audio_dir = output_dir / "audio"
        audio_dir.mkdir()
        if resume_from is not None:
            for record in resume_records:
                relative = Path(record["relative_path"])
                shutil.copy2(resume_from / relative, output_dir / relative)
            shutil.copy2(resume_from / "media-manifest.jsonl", output_dir / "media-manifest.jsonl")
            previous_exclusions = resume_from / "duration-exclusions.jsonl"
            if previous_exclusions.is_file():
                shutil.copy2(previous_exclusions, output_dir / previous_exclusions.name)
        run_path = output_dir / "run-metadata.json"
        file_manifest = output_dir / "media-manifest.jsonl"
        run = {
            "status": "IN_PROGRESS",
            "source_url": url,
            "archive_size_bytes": archive_size,
            "archive_md5_publisher_pin": BSD35K_AUDIO_MD5,
            "selected_ids_sha256": hashlib.sha256(
                "\n".join(sorted(candidate_ids)).encode()
            ).hexdigest(),
            "selected_examples": len(selected),
            "selection_policy": (
                "explicit_ids" if include_ids is not None else "all_eligible_or_limit"
            ),
            "requested_ids_file_sha256": requested_ids_file_sha256,
            "selected_uncompressed_bytes": selected_bytes,
            "output_dir": str(output_dir),
            "audio_payload_accessed": True,
            "non_allowlisted_audio_payload_accessed": False,
            "dcase_evaluation_media_or_labels_accessed": False,
            "model_or_gpu_used": False,
            "range_request_count_before_payload": remote.requests,
            "range_bytes_before_payload": remote.bytes_received,
            "completed_examples": len(resume_records),
            "excluded_examples": len(resume_exclusions),
            "processed_examples": resume_processed,
            "resumed_from_output": str(resume_from) if resume_from is not None else None,
            "resumed_from_manifest_sha256": (
                hashlib.sha256((resume_from / "media-manifest.jsonl").read_bytes()).hexdigest()
                if resume_from is not None
                else None
            ),
        }
        run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

        header_ranges: list[tuple[int, int]] = []
        header_rows: list[tuple[dict[str, str], zipfile.ZipInfo]] = []
        for row, info in selected[resume_processed:]:
            expected_name = f"audio/{row['sound_id']}.wav"
            if info.filename != expected_name:
                raise ValueError(f"unexpected archive path for selected sound {row['sound_id']}")
            name_length = len(_filename_bytes(info))
            header_ranges.append((info.header_offset, info.header_offset + 30 + name_length - 1))
            header_rows.append((row, info))

        audio_hashes: list[str] = [str(record["file_sha256"]) for record in resume_records]
        manifest_rows: list[dict[str, Any]] = list(resume_records)
        exclusion_rows: list[dict[str, Any]] = list(resume_exclusions)
        manifest_mode = "a" if resume_records else "w"
        exclusion_path = output_dir / "duration-exclusions.jsonl"
        exclusion_mode = "a" if resume_exclusions else "w"
        with file_manifest.open(manifest_mode, encoding="utf-8", newline="\n") as manifest_output:
            with exclusion_path.open(
                exclusion_mode, encoding="utf-8", newline="\n"
            ) as exclusion_output:
                for batch_start in range(0, len(header_rows), batch_size):
                    header_batch = header_rows[batch_start : batch_start + batch_size]
                    range_batch = header_ranges[batch_start : batch_start + batch_size]
                    header_parts = fetch_ranges(url, range_batch, total_size=archive_size)
                    data_offsets: list[tuple[dict[str, str], zipfile.ZipInfo, int]] = []
                    for row, info in header_batch:
                        header_and_name = header_parts[
                            header_ranges[batch_start + len(data_offsets)]
                        ]
                        data_offsets.append((row, info, _data_start(info, header_and_name)))
                    payload_ranges = [
                        (data_offset, data_offset + info.compress_size - 1)
                        for _row, info, data_offset in data_offsets
                    ]
                    payload_parts = fetch_ranges(url, payload_ranges, total_size=archive_size)
                    for row, info, data_offset in data_offsets:
                        compressed = payload_parts[
                            (data_offset, data_offset + info.compress_size - 1)
                        ]
                        audio_bytes = _unpack_audio(info, compressed)
                        try:
                            audio_shape = _validate_wav(audio_bytes)
                        except ValueError as exc:
                            if str(exc) != "audio duration exceeds the publisher's 30-second cap":
                                raise
                            audio_shape = _validate_wav(audio_bytes, allow_overlong=True)
                            exclusion_rows.append(
                                {
                                    "sound_id": row["sound_id"],
                                    "class": row["class"],
                                    "license": row["license_id"],
                                    "uploader": row["uploader"],
                                    "exclusion_reason": "duration_exceeds_30_seconds",
                                    "file_bytes": len(audio_bytes),
                                    "file_sha256": hashlib.sha256(audio_bytes).hexdigest(),
                                    "archive_crc32": f"{info.CRC:08x}",
                                    "audio_shape": audio_shape,
                                }
                            )
                            exclusion_output.write(
                                json.dumps(exclusion_rows[-1], sort_keys=True) + "\n"
                            )
                            exclusion_output.flush()
                            continue
                        destination = audio_dir / f"{row['sound_id']}.wav"
                        destination.write_bytes(audio_bytes)
                        file_hash = hashlib.sha256(audio_bytes).hexdigest()
                        audio_hashes.append(file_hash)
                        record = {
                            "sound_id": row["sound_id"],
                            "relative_path": f"audio/{row['sound_id']}.wav",
                            "class": row["class"],
                            "license": row["license_id"],
                            "license_url": row["license"],
                            "uploader": row["uploader"],
                            "attribution": (
                                f"Freesound sound {row['sound_id']} by {row['uploader']}"
                            ),
                            "source_page": ATTRIBUTION_URL.format(sound_id=row["sound_id"]),
                            "file_bytes": len(audio_bytes),
                            "file_sha256": file_hash,
                            "archive_crc32": f"{info.CRC:08x}",
                            "audio_shape": audio_shape,
                        }
                        manifest_output.write(json.dumps(record, sort_keys=True) + "\n")
                        manifest_output.flush()
                        manifest_rows.append(record)

                    run["completed_examples"] = len(manifest_rows)
                    run["excluded_examples"] = len(exclusion_rows)
                    run["processed_examples"] = len(manifest_rows) + len(exclusion_rows)
                    run["last_processed_sound_id"] = selected[
                        len(manifest_rows) + len(exclusion_rows) - 1
                    ][0]["sound_id"]
                    run["media_manifest_sha256"] = hashlib.sha256(
                        file_manifest.read_bytes()
                    ).hexdigest()
                    run["duration_exclusions_sha256"] = hashlib.sha256(
                        exclusion_path.read_bytes()
                    ).hexdigest()
                    run["decoded_bytes_so_far"] = sum(
                        int(item["file_bytes"]) for item in manifest_rows
                    ) + sum(int(item["file_bytes"]) for item in exclusion_rows)
                    temporary_run_path = run_path.with_suffix(".json.tmp")
                    temporary_run_path.write_text(
                        json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                    )
                    temporary_run_path.replace(run_path)

        run.update(
            {
                "status": "COMPLETE",
                "completed_examples": len(manifest_rows),
                "excluded_examples": len(exclusion_rows),
                "processed_examples": len(manifest_rows) + len(exclusion_rows),
                "class_counts": dict(
                    sorted(Counter(row["class"] for row in manifest_rows).items())
                ),
                "license_counts": dict(
                    sorted(Counter(row["license"] for row in manifest_rows).items())
                ),
                "decoded_bytes": sum(row["file_bytes"] for row in manifest_rows),
                "payload_sha256_set": hashlib.sha256(
                    "\n".join(sorted(audio_hashes)).encode()
                ).hexdigest(),
                "range_request_count_total": remote.requests,
                "range_payload_bytes_total": remote.bytes_received,
                "media_manifest_sha256": hashlib.sha256(file_manifest.read_bytes()).hexdigest(),
                "duration_exclusions_sha256": hashlib.sha256(
                    exclusion_path.read_bytes()
                ).hexdigest(),
                "duration_exclusion_reason_counts": dict(
                    sorted(Counter(row["exclusion_reason"] for row in exclusion_rows).items())
                ),
                "decode_checks": {
                    "mono": True,
                    "sample_rate_hz": 44_100,
                    "pcm_bits": 16,
                    "duration_max_seconds": 30,
                    "zip_crc_verified": True,
                    "wav_frames_decoded": True,
                },
            }
        )
        run_path.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bsd35k_metadata_zip", type=Path)
    parser.add_argument("bsd10k_metadata_zip", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="deterministic license-stratified smoke count")
    parser.add_argument(
        "--include-ids-file",
        type=Path,
        help="newline-delimited explicit eligible sound IDs for a separate subset acquisition",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="verify and copy an incomplete deterministic prefix into a new output directory",
    )
    args = parser.parse_args()
    include_ids: set[str] | None = None
    ids_file_sha256: str | None = None
    if args.include_ids_file is not None:
        ids_bytes = args.include_ids_file.read_bytes()
        ids_file_sha256 = hashlib.sha256(ids_bytes).hexdigest()
        ids = [line.strip() for line in ids_bytes.decode("utf-8").splitlines() if line.strip()]
        if len(ids) != len(set(ids)):
            raise ValueError("explicit ID file contains duplicate IDs")
        include_ids = set(ids)
    result = acquire(
        args.bsd35k_metadata_zip,
        args.bsd10k_metadata_zip,
        args.output,
        limit=args.limit,
        batch_size=args.batch_size,
        resume_from=args.resume_from,
        include_ids=include_ids,
        requested_ids_file_sha256=ids_file_sha256,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
