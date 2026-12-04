"""Resumable, hash-verified range download for an approved LibriSpeech archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def parse_content_range(value: str) -> tuple[int, int, int]:
    unit, _, value = value.partition(" ")
    interval, slash, total = value.partition("/")
    start, dash, end = interval.partition("-")
    if unit != "bytes" or not slash or not dash or total == "*":
        raise ValueError(f"invalid Content-Range: {value!r}")
    parsed = int(start), int(end), int(total)
    if parsed[0] < 0 or parsed[1] < parsed[0] or parsed[2] <= parsed[1]:
        raise ValueError(f"invalid Content-Range bounds: {value!r}")
    return parsed


def validate_range_response(
    *, status: int, headers, start: int, end: int, total: int, expected_etag: str
) -> None:
    if status != 206:
        raise ValueError(f"expected HTTP 206, got {status}")
    actual = parse_content_range(headers.get("Content-Range", ""))
    if actual != (start, end, total):
        raise ValueError(f"unexpected Content-Range: {actual}, expected {(start, end, total)}")
    if headers.get("ETag", "").strip('"') != expected_etag.strip('"'):
        raise ValueError("range response ETag differs from the pinned archive ETag")


def request_archive_info(url: str, expected_etag: str) -> tuple[int, str]:
    request = Request(url, headers={"Range": "bytes=0-0", "User-Agent": "tiny-omni-decision/1"})
    with urlopen(request, timeout=60) as response:
        validate_range_response(
            status=response.status,
            headers=response.headers,
            start=0,
            end=0,
            total=int(response.headers.get("Content-Range", "").rsplit("/", 1)[-1]),
            expected_etag=expected_etag,
        )
        if response.read() != b"\x1f":
            raise ValueError("archive range probe did not return the gzip magic byte")
        etag = response.headers.get("ETag", "").strip('"')
        total = int(response.headers["Content-Range"].rsplit("/", 1)[-1])
    return total, etag


def fetch_range(
    url: str, start: int, end: int, total: int, expected_etag: str, retries: int = 5
) -> tuple[int, bytes, str]:
    last_error: Exception | None = None
    for attempt in range(retries):
        request = Request(
            url,
            headers={
                "Range": f"bytes={start}-{end}",
                "If-Match": f'"{expected_etag.strip(chr(34))}"',
                "User-Agent": "tiny-omni-decision/1",
            },
        )
        try:
            with urlopen(request, timeout=180) as response:
                validate_range_response(
                    status=response.status,
                    headers=response.headers,
                    start=start,
                    end=end,
                    total=total,
                    expected_etag=expected_etag,
                )
                payload = response.read()
                if len(payload) != end - start + 1:
                    raise ValueError("range payload length does not match requested interval")
                return start, payload, hashlib.sha256(payload).hexdigest()
        except (HTTPError, TimeoutError, OSError, ValueError) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"failed to fetch bytes {start}-{end}: {last_error}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_state(path: Path, state: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(state, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _read_and_check_completed(partial: Path, state: dict, chunk_size: int, total: int) -> None:
    if not partial.is_file() or partial.stat().st_size != total:
        raise ValueError("partial archive size does not match the pinned content length")
    with partial.open("rb") as stream:
        for raw_index, expected_hash in state["completed"].items():
            index = int(raw_index)
            start = index * chunk_size
            end = min(start + chunk_size, total) - 1
            stream.seek(start)
            actual_hash = hashlib.sha256(stream.read(end - start + 1)).hexdigest()
            if actual_hash != expected_hash:
                raise ValueError(f"saved range {index} failed its SHA-256 resume check")


def download_archive(
    *,
    url: str,
    destination: Path,
    expected_bytes: int,
    expected_md5: str,
    expected_etag: str,
    chunk_size: int = 8 * 1024 * 1024,
    workers: int = 4,
) -> dict:
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite archive: {destination}")
    if chunk_size < 1024 * 1024 or workers < 1:
        raise ValueError("chunk size must be >=1 MiB and workers must be positive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    total, etag = request_archive_info(url, expected_etag)
    if total != expected_bytes or etag.strip('"') != expected_etag.strip('"'):
        raise ValueError("remote content length or ETag differs from the pinned source")

    partial = destination.with_suffix(destination.suffix + ".partial")
    state_path = destination.with_suffix(destination.suffix + ".ranges.json")
    expected_state = {
        "schema_version": 1,
        "url": url,
        "expected_bytes": total,
        "expected_md5": expected_md5,
        "etag": etag,
        "chunk_size": chunk_size,
        "completed": {},
    }
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state_keys = (
            "schema_version",
            "url",
            "expected_bytes",
            "expected_md5",
            "etag",
            "chunk_size",
        )
        for key in state_keys:
            if state.get(key) != expected_state[key]:
                raise ValueError(f"resume receipt does not match the pinned source field {key}")
        _read_and_check_completed(partial, state, chunk_size, total)
    else:
        if partial.exists():
            raise ValueError("unreceipted partial archive exists; refusing unsafe resume")
        with partial.open("wb") as stream:
            stream.truncate(total)
            stream.flush()
            os.fsync(stream.fileno())
        state = expected_state
        _write_state(state_path, state)

    ranges = []
    count = (total + chunk_size - 1) // chunk_size
    for index in range(count):
        if str(index) in state["completed"]:
            continue
        start = index * chunk_size
        end = min(start + chunk_size, total) - 1
        ranges.append((index, start, end))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {}
        range_iter = iter(ranges)
        for _ in range(min(workers, len(ranges))):
            index, start, end = next(range_iter)
            future = executor.submit(fetch_range, url, start, end, total, etag)
            pending[future] = (index, start, end)

        completed_since_sync = 0
        while pending:
            future = next(as_completed(pending))
            index, expected_start, expected_end = pending.pop(future)
            start, payload, payload_hash = future.result()
            if start != expected_start or len(payload) != expected_end - expected_start + 1:
                raise ValueError("range worker returned an unexpected byte interval")
            with partial.open("r+b", buffering=0) as stream:
                stream.seek(start)
                stream.write(payload)
                os.fsync(stream.fileno())
            state["completed"][str(index)] = payload_hash
            completed_since_sync += 1
            if completed_since_sync >= 8:
                _write_state(state_path, state)
                completed_since_sync = 0
                print(f"verified ranges: {len(state['completed'])}/{count}", flush=True)
            try:
                next_index, next_start, next_end = next(range_iter)
            except StopIteration:
                continue
            next_future = executor.submit(
                fetch_range, url, next_start, next_end, total, etag
            )
            pending[next_future] = (next_index, next_start, next_end)
        _write_state(state_path, state)

    if len(state["completed"]) != count:
        raise RuntimeError("range acquisition ended with missing chunks")
    actual_md5 = md5_file(partial)
    if actual_md5 != expected_md5:
        raise ValueError(f"archive MD5 mismatch: {actual_md5} != {expected_md5}")
    actual_sha256 = sha256_file(partial)
    os.replace(partial, destination)
    receipt = {
        "schema_version": 1,
        "source_url": url,
        "license": "CC BY 4.0 (OpenSLR SLR12)",
        "expected_bytes": total,
        "archive_md5": actual_md5,
        "archive_sha256": actual_sha256,
        "etag": etag,
        "chunk_size": chunk_size,
        "workers": workers,
        "completed_ranges": count,
        "verified_at_utc": datetime.now(UTC).isoformat(),
    }
    _write_state(destination.with_suffix(destination.suffix + ".receipt.json"), receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--expected-bytes", required=True, type=int)
    parser.add_argument("--expected-md5", required=True)
    parser.add_argument("--expected-etag", required=True)
    parser.add_argument("--chunk-size", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = download_archive(
        url=args.url,
        destination=args.destination,
        expected_bytes=args.expected_bytes,
        expected_md5=args.expected_md5,
        expected_etag=args.expected_etag,
        chunk_size=args.chunk_size,
        workers=args.workers,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
