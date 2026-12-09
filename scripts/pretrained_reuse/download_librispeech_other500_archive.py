"""Resume and checksum the pinned OpenSLR train-other-500 archive in ranges."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import requests

ARCHIVE_BYTES = 30_593_501_606
ARCHIVE_MD5 = "d1a0fd59409feb2c614ce4d30c387708"
ARCHIVE_URL = "https://openslr.magicdatatech.com/resources/12/train-other-500.tar.gz"
SEGMENT_COUNT = 8
_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


def segment_bounds(total_bytes: int, segment_count: int, index: int) -> tuple[int, int]:
    """Return inclusive, evenly divided byte bounds for one segment."""
    if total_bytes <= 0 or segment_count <= 0 or not 0 <= index < segment_count:
        raise ValueError("invalid segment arguments")
    width = (total_bytes + segment_count - 1) // segment_count
    start = index * width
    end = min(total_bytes, start + width) - 1
    if start >= total_bytes:
        raise ValueError("segment index exceeds archive length")
    return start, end


def validate_content_range(value: str | None, start: int, end: int, total: int) -> None:
    """Fail closed unless a response describes exactly the requested range."""
    match = _CONTENT_RANGE.fullmatch(value or "")
    if not match or tuple(map(int, match.groups())) != (start, end, total):
        raise ValueError(f"unexpected Content-Range: {value!r}")


def assemble_segments(
    segment_paths: list[Path],
    output_path: Path,
    *,
    expected_bytes: int,
    expected_md5: str,
) -> tuple[str, str]:
    """Concatenate verified-length segments and publish only a checksum match."""
    if output_path.exists():
        raise FileExistsError(output_path)
    temporary = output_path.with_name(output_path.name + ".assembled.part")
    if temporary.exists():
        raise FileExistsError(temporary)
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    total = 0
    with temporary.open("xb") as destination:
        for path in segment_paths:
            with path.open("rb") as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    destination.write(block)
                    md5.update(block)
                    sha256.update(block)
                    total += len(block)
        destination.flush()
        os.fsync(destination.fileno())
    actual_md5 = md5.hexdigest()
    if total != expected_bytes or actual_md5 != expected_md5:
        raise ValueError(
            f"archive verification failed: bytes={total}, md5={actual_md5}; "
            f"partial assembly retained at {temporary}"
        )
    actual_sha256 = sha256.hexdigest()
    temporary.replace(output_path)
    return actual_md5, actual_sha256


def _download_one_segment(
    index: int,
    *,
    segment_dir: Path,
    total_bytes: int,
    segment_count: int,
    progress_lock: threading.Lock,
    progress: dict[str, int],
    stop_event: threading.Event,
) -> Path:
    start, end = segment_bounds(total_bytes, segment_count, index)
    path = segment_dir / f"segment-{index:02d}.part"
    expected_length = end - start + 1
    if path.exists() and path.stat().st_size > expected_length:
        raise ValueError(f"segment is larger than its pinned range: {path}")
    failures = 0
    while not stop_event.is_set():
        existing = path.stat().st_size if path.exists() else 0
        if existing == expected_length:
            return path
        request_start = start + existing
        try:
            with requests.get(
                ARCHIVE_URL,
                headers={
                    "Accept-Encoding": "identity",
                    "Range": f"bytes={request_start}-{end}",
                },
                stream=True,
                allow_redirects=True,
                timeout=(20, 180),
            ) as response:
                if response.status_code != 206:
                    raise ValueError(f"range request returned HTTP {response.status_code}")
                validate_content_range(
                    response.headers.get("Content-Range"),
                    request_start,
                    end,
                    total_bytes,
                )
                mode = "ab" if existing else "xb"
                with path.open(mode) as destination:
                    for block in response.iter_content(chunk_size=4 * 1024 * 1024):
                        if stop_event.is_set():
                            break
                        if not block:
                            continue
                        destination.write(block)
                        with progress_lock:
                            progress["bytes"] += len(block)
                    destination.flush()
                    os.fsync(destination.fileno())
            if stop_event.is_set():
                return path
            if path.stat().st_size > expected_length:
                raise ValueError(f"range response exceeded expected size for {path}")
            failures = 0
        except Exception as exc:
            failures += 1
            print(
                f"segment={index} retry={failures} offset={request_start} "
                f"error={type(exc).__name__}: {exc}",
                flush=True,
            )
            if failures >= 5:
                stop_event.set()
                raise
            time.sleep(min(5 * failures, 30))
    return path


def download_archive(output_dir: Path, *, workers: int = SEGMENT_COUNT) -> dict[str, object]:
    """Download resumable byte ranges, assemble, and verify official MD5."""
    acquisition_started_utc = datetime.now(UTC).isoformat()
    if workers != SEGMENT_COUNT:
        raise ValueError(f"worker count is fixed at {SEGMENT_COUNT} for this acquisition")
    archive_path = output_dir / "train-other-500.tar.gz"
    if archive_path.exists():
        raise FileExistsError(archive_path)
    segment_dir = output_dir / "segments"
    segment_dir.mkdir(parents=True, exist_ok=True)
    legacy_partial = output_dir / "train-other-500.tar.gz.part"
    first_segment = segment_dir / "segment-00.part"
    if legacy_partial.exists() and not first_segment.exists():
        legacy_partial.replace(first_segment)

    lengths = [
        segment_bounds(ARCHIVE_BYTES, SEGMENT_COUNT, index)[1]
        - segment_bounds(ARCHIVE_BYTES, SEGMENT_COUNT, index)[0]
        + 1
        for index in range(SEGMENT_COUNT)
    ]
    progress = {"bytes": 0}
    for index, length in enumerate(lengths):
        segment = segment_dir / f"segment-{index:02d}.part"
        progress["bytes"] += segment.stat().st_size if segment.exists() else 0
        if segment.exists() and segment.stat().st_size > length:
            raise ValueError(f"segment exceeds pinned range: {segment}")
    progress_lock = threading.Lock()
    stop_event = threading.Event()
    started = time.monotonic()
    last_report = started
    last_bytes = progress["bytes"]
    print(
        f"resume_bytes={progress['bytes']} expected_bytes={ARCHIVE_BYTES} workers={workers}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                _download_one_segment,
                index,
                segment_dir=segment_dir,
                total_bytes=ARCHIVE_BYTES,
                segment_count=SEGMENT_COUNT,
                progress_lock=progress_lock,
                progress=progress,
                stop_event=stop_event,
            )
            for index in range(SEGMENT_COUNT)
        ]
        while any(not future.done() for future in futures):
            time.sleep(5)
            now = time.monotonic()
            if now - last_report >= 15:
                current = progress["bytes"]
                elapsed = now - started
                rate = (current - last_bytes) / max(now - last_report, 1e-6) / 1_000_000
                average_rate = current / max(elapsed, 1e-6)
                eta = (ARCHIVE_BYTES - current) / max(average_rate, 1)
                print(
                    f"progress={current}/{ARCHIVE_BYTES} bytes "
                    f"({100 * current / ARCHIVE_BYTES:.1f}%) current_MB_s={rate:.2f} "
                    f"elapsed_s={elapsed:.0f} eta_s={eta:.0f}",
                    flush=True,
                )
                last_report = now
                last_bytes = current
        for future in futures:
            future.result()

    segment_paths = [segment_dir / f"segment-{index:02d}.part" for index in range(SEGMENT_COUNT)]
    for path, length in zip(segment_paths, lengths, strict=True):
        if not path.is_file() or path.stat().st_size != length:
            raise ValueError(f"incomplete pinned segment: {path}")
    md5, sha256 = assemble_segments(
        segment_paths,
        archive_path,
        expected_bytes=ARCHIVE_BYTES,
        expected_md5=ARCHIVE_MD5,
    )
    for path in segment_paths:
        path.unlink()
    segment_dir.rmdir()
    result: dict[str, object] = {
        "schema_version": 1,
        "source": "OpenSLR SLR12 train-other-500",
        "download_url": ARCHIVE_URL,
        "license": "CC BY 4.0",
        "expected_archive_bytes": ARCHIVE_BYTES,
        "archive_bytes": archive_path.stat().st_size,
        "official_md5": md5,
        "sha256": sha256,
        "segments": SEGMENT_COUNT,
        "workers": workers,
        "archive_path": str(archive_path),
        "verified_utc": datetime.now(UTC).isoformat(),
        "acquisition_started_utc": acquisition_started_utc,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    receipt_path = output_dir / "download-receipt.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    receipt_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=SEGMENT_COUNT)
    args = parser.parse_args()
    print(json.dumps(download_archive(args.output_dir, workers=args.workers), indent=2))


if __name__ == "__main__":
    main()
