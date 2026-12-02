"""Resume the pinned Zenodo ADL archive download without discarding partial bytes."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

RECORD_ID = 7937591
CHUNK_BYTES = 8 * 1024 * 1024
MAX_RANGE_RETRIES = 4
RETRY_DELAY_SECONDS = 1.0
CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


class InterruptedRangeBody(ConnectionError):
    """A validated range ended before its declared byte count arrived."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _append_history(path: Path, entry: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(entry, sort_keys=True, separators=(",", ":")))
        stream.write("\n")
        stream.flush()


def _verified_entry(key: str, path: Path, record_file: dict[str, Any]) -> dict[str, Any]:
    size = path.stat().st_size
    expected_size = int(record_file["size"])
    expected_md5 = record_file["checksum"].removeprefix("md5:").lower()
    if size != expected_size:
        raise ValueError(f"{key}: expected {expected_size} bytes, found {size}")
    actual_md5 = _md5(path)
    if actual_md5 != expected_md5:
        raise ValueError(f"{key}: official MD5 mismatch")
    return {
        "key": key,
        "bytes": size,
        "official_md5": expected_md5,
        "actual_md5": actual_md5,
        "sha256": _sha256(path),
        "status": "verified",
    }


def _request_range(
    url: str,
    start: int,
    end: int,
    total: int,
    opener: Callable[..., Any],
) -> Any:
    request = urllib.request.Request(
        url,
        headers={"Range": f"bytes={start}-{end}"},
    )
    response = opener(request, timeout=120)
    status = getattr(response, "status", None)
    content_range = response.headers.get("Content-Range", "")
    match = CONTENT_RANGE.fullmatch(content_range)
    if status != 206 or match is None:
        response.close()
        raise RuntimeError(
            f"Range request not honored (status={status}, Content-Range={content_range!r})"
        )
    actual_start, actual_end, actual_total = map(int, match.groups())
    if (actual_start, actual_end, actual_total) != (start, end, total):
        response.close()
        raise RuntimeError(
            f"Unexpected Content-Range {content_range!r}; expected bytes {start}-{end}/{total}"
        )
    content_length = response.headers.get("Content-Length")
    if content_length is not None and int(content_length) != end - start + 1:
        response.close()
        raise RuntimeError("Content-Length does not match the requested byte range")
    return response


def resume_archive(
    record_file: dict[str, Any],
    output_dir: Path,
    history_path: Path,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    key = str(record_file["key"])
    total = int(record_file["size"])
    final_path = output_dir / key
    partial_path = output_dir / f"{key}.part"
    if final_path.exists():
        receipt = _verified_entry(key, final_path, record_file)
        _append_history(history_path, receipt)
        return receipt

    if partial_path.exists() and partial_path.stat().st_size > total:
        raise ValueError(f"{key}: partial file is larger than the pinned source")
    if not partial_path.exists():
        partial_path.touch()

    try:
        with partial_path.open("ab") as destination:
            range_retries = 0
            while destination.tell() < total:
                start = destination.tell()
                end = min(start + CHUNK_BYTES - 1, total - 1)
                retryable_error: Exception | None = None
                try:
                    response = _request_range(
                        str(record_file["links"]["self"]), start, end, total, opener
                    )
                    try:
                        remaining = end - start + 1
                        while remaining:
                            block = response.read(min(1024 * 1024, remaining))
                            if not block:
                                raise InterruptedRangeBody(
                                    f"Interrupted range body for {key} at byte {destination.tell()}"
                                )
                            destination.write(block)
                            destination.flush()
                            remaining -= len(block)
                        if response.read(1):
                            raise RuntimeError(f"Range body exceeded requested length for {key}")
                    finally:
                        response.close()
                    range_retries = 0
                except urllib.error.HTTPError as error:
                    if error.code not in {408, 425, 429} and not 500 <= error.code < 600:
                        raise
                    retryable_error: Exception = error
                except (
                    urllib.error.URLError,
                    TimeoutError,
                    ConnectionError,
                    http.client.HTTPException,
                ) as error:
                    retryable_error = error

                if retryable_error is not None:
                    range_retries += 1
                    if range_retries > MAX_RANGE_RETRIES:
                        raise retryable_error
                    _append_history(
                        history_path,
                        {
                            "key": key,
                            "status": "retry",
                            "attempt": range_retries,
                            "byte_offset": destination.tell(),
                            "error": str(retryable_error),
                        },
                    )
                    time.sleep(RETRY_DELAY_SECONDS * range_retries)
        receipt = _verified_entry(key, partial_path, record_file)
        partial_path.rename(final_path)
        _append_history(history_path, receipt)
        return receipt
    except Exception as error:
        _append_history(
            history_path,
            {"key": key, "status": "failed", "error": str(error)},
        )
        raise


def resume_downloads(record_path: Path, output_dir: Path, history_path: Path) -> None:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("id") != RECORD_ID or record["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Unexpected Zenodo record ID or license")
    files = sorted(
        (item for item in record["files"] if re.fullmatch(r"\d{2}_.+\.zip", item["key"])),
        key=lambda item: item["key"],
    )
    if len(files) != 25:
        raise ValueError(f"Expected 25 class archives, found {len(files)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.touch(exist_ok=True)
    for item in files:
        destination = output_dir / item["key"]
        if destination.exists():
            receipt = _verified_entry(item["key"], destination, item)
            previous = next(
                (
                    json.loads(line)
                    for line in reversed(history_path.read_text(encoding="utf-8").splitlines())
                    if json.loads(line).get("key") == item["key"]
                ),
                None,
            )
            if previous != receipt:
                _append_history(history_path, receipt)
            continue
        receipt = resume_archive(item, output_dir, history_path)
        print(f"VERIFIED {receipt['key']} {receipt['bytes']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record_json", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("download_history_jsonl", type=Path)
    args = parser.parse_args()
    resume_downloads(args.record_json, args.output_dir, args.download_history_jsonl)
    print(f"COMPLETE {args.output_dir}")


if __name__ == "__main__":
    main()
