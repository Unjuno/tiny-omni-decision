"""Download the pinned VizWiz training-image archive with safe range resume."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

IMAGE_ARCHIVE_URL = "https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip"
IMAGE_ARCHIVE_BYTES = 11_298_421_598
IMAGE_ARCHIVE_ETAG = '"2a1703b5e-59afdc1e58080"'
DEFAULT_DISK_RESERVE_BYTES = 20 * 1024**3
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


class ArchiveIntegrityError(RuntimeError):
    """Raised when the response does not match the pinned VizWiz archive."""


@dataclass(frozen=True)
class DownloadResult:
    path: Path
    bytes: int
    sha256: str
    etag: str
    resumed_from_bytes: int
    http_responses: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _status(response: object) -> int:
    status = getattr(response, "status", None)
    if status is None:
        status = response.getcode()  # type: ignore[attr-defined]
    return int(status)


def download_archive(
    *,
    output_path: Path,
    expected_bytes: int = IMAGE_ARCHIVE_BYTES,
    etag: str = IMAGE_ARCHIVE_ETAG,
    source_url: str = IMAGE_ARCHIVE_URL,
    max_retries: int = 5,
    reserve_bytes: int = DEFAULT_DISK_RESERVE_BYTES,
    chunk_bytes: int = 1 << 20,
    timeout_seconds: int = 120,
    opener: Callable[..., object] = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
) -> DownloadResult:
    """Download one pinned HTTPS archive, preserving valid partial bytes."""
    if expected_bytes <= 0 or chunk_bytes <= 0 or max_retries < 0:
        raise ValueError("archive size/chunk must be positive and retries nonnegative")
    if not etag or etag.startswith("W/"):
        raise ValueError("a strong, non-empty ETag is required")
    if not source_url.startswith("https://"):
        raise ValueError("archive source must use HTTPS")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    initial_size = output_path.stat().st_size if output_path.exists() else 0
    if initial_size > expected_bytes:
        raise ArchiveIntegrityError("existing partial exceeds the pinned archive size")
    responses = 0
    failures = 0

    while True:
        offset = output_path.stat().st_size if output_path.exists() else 0
        if offset == expected_bytes:
            break
        free = shutil.disk_usage(output_path.parent).free
        if free < expected_bytes - offset + reserve_bytes:
            raise OSError("insufficient disk space to finish archive and keep reserve")

        headers = {"If-Match": etag, "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-{expected_bytes - 1}"
        request = urllib.request.Request(source_url, headers=headers)
        try:
            response = opener(request, timeout=timeout_seconds)
            responses += 1
            with response:  # type: ignore[attr-defined]
                status = _status(response)
                response_headers = response.headers  # type: ignore[attr-defined]
                if response_headers.get("ETag") != etag:
                    raise ArchiveIntegrityError("response ETag differs from pinned source")

                if status == 200 and offset == 0:
                    start, end, total = 0, expected_bytes - 1, expected_bytes
                    content_length = response_headers.get("Content-Length")
                    if content_length is None or int(content_length) != expected_bytes:
                        raise ArchiveIntegrityError("full response size differs from pin")
                    mode = "wb"
                elif status == 206:
                    content_range = response_headers.get("Content-Range", "")
                    match = _CONTENT_RANGE.fullmatch(content_range)
                    if match is None:
                        raise ArchiveIntegrityError("missing/malformed Content-Range")
                    start, end, total = map(int, match.groups())
                    content_length = response_headers.get("Content-Length")
                    if (
                        start != offset
                        or total != expected_bytes
                        or end >= expected_bytes
                        or content_length is None
                        or int(content_length) != end - start + 1
                    ):
                        raise ArchiveIntegrityError("range response differs from pin/offset")
                    mode = "ab" if offset else "wb"
                else:
                    raise ArchiveIntegrityError(
                        f"unexpected HTTP status {status} at offset {offset}"
                    )

                remaining = end - start + 1
                with output_path.open(mode) as target:
                    while remaining:
                        block = response.read(min(chunk_bytes, remaining))  # type: ignore[attr-defined]
                        if not block:
                            raise urllib.error.URLError("connection ended before range completed")
                        if len(block) > remaining:
                            raise ArchiveIntegrityError("response exceeded pinned range")
                        target.write(block)
                        remaining -= len(block)
                    target.flush()
            failures = 0
        except ArchiveIntegrityError:
            raise
        except urllib.error.HTTPError as error:
            if error.code not in {408, 429} and not 500 <= error.code < 600:
                raise ArchiveIntegrityError(f"server rejected range: HTTP {error.code}") from error
            failures += 1
            if failures > max_retries:
                raise RuntimeError(
                    "archive download failed; partial bytes were preserved"
                ) from error
            sleep(min(2 ** (failures - 1), 30))
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            failures += 1
            if failures > max_retries:
                raise RuntimeError(
                    "archive download failed; partial bytes were preserved"
                ) from error
            sleep(min(2 ** (failures - 1), 30))

    actual_bytes = output_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ArchiveIntegrityError("downloaded size differs from pinned archive size")
    return DownloadResult(
        path=output_path,
        bytes=actual_bytes,
        sha256=_sha256_file(output_path),
        etag=etag,
        resumed_from_bytes=initial_size,
        http_responses=responses,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="use a fresh attempt's .zip.partial path",
    )
    parser.add_argument("--reserve-gib", type=float, default=20.0)
    parser.add_argument("--source-url", default=IMAGE_ARCHIVE_URL)
    parser.add_argument("--expected-bytes", type=int, default=IMAGE_ARCHIVE_BYTES)
    parser.add_argument("--etag", default=IMAGE_ARCHIVE_ETAG)
    parser.add_argument(
        "--last-modified", default="Tue, 31 Dec 2019 10:52:34 GMT"
    )
    args = parser.parse_args()
    if args.output.suffix.casefold() != ".partial":
        parser.error("--output must end in .partial")
    final_path = args.output.with_suffix("")
    receipt_path = final_path.parent / "download-receipt.json"
    if final_path.exists() or receipt_path.exists():
        parser.error("final archive or receipt already exists; refusing to overwrite")
    result = download_archive(
        output_path=args.output,
        reserve_bytes=int(args.reserve_gib * 1024**3),
        source_url=args.source_url,
        expected_bytes=args.expected_bytes,
        etag=args.etag,
    )
    args.output.replace(final_path)
    receipt = {
        **asdict(result),
        "path": str(final_path),
        "source_url": args.source_url,
        "last_modified": args.last_modified,
    }
    with receipt_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
