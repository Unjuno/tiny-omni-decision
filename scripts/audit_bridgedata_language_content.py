"""Audit BridgeData language text and cross-session normalized duplicates."""

from __future__ import annotations

import argparse
import binascii
import email.parser
import email.policy
import gzip
import hashlib
import json
import re
import statistics
import struct
import time
import unicodedata
import urllib.error
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

SOURCE_URL = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/demos_8_17.zip"
LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
LOCAL_SIGNATURE = 0x04034B50
RANGE_BLOCK_BYTES = 512
MAX_LANGUAGE_BYTES = 64 * 1024
USER_AGENT = "tiny-omni-bridge-language-audit/1"


def normalize_instruction(text: str) -> str:
    """Match the source converter's confidence-line removal, then normalize."""
    lines = [line.strip() for line in text.splitlines() if "confidence" not in line.casefold()]
    value = unicodedata.normalize("NFC", " ".join(lines)).casefold()
    return " ".join(value.split())


def parse_multipart_ranges(content_type: str, body: bytes) -> dict[int, bytes]:
    message = email.parser.BytesParser(policy=email.policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
    )
    if not message.is_multipart():
        raise ValueError("multi-range response was not MIME multipart")
    result: dict[int, bytes] = {}
    for part in message.iter_parts():
        content_range = part.get("Content-Range", "")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
        if match is None:
            raise ValueError(f"malformed Content-Range part: {content_range!r}")
        start, end, _total = map(int, match.groups())
        payload = part.get_payload(decode=True)
        if payload is None or len(payload) != end - start + 1:
            raise ValueError("multipart range part has an invalid byte count")
        if start in result:
            raise ValueError(f"duplicate multipart range start {start}")
        result[start] = payload
    return result


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Coalesce overlapping/adjacent ranges to match HTTP server behavior."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def fetch_ranges(
    ranges: list[tuple[int, int]], *, url: str, etag: str, archive_bytes: int
) -> dict[int, bytes]:
    if not ranges or len(ranges) > 192:
        raise ValueError("batch must contain between 1 and 192 byte ranges")
    for start, end in ranges:
        if start < 0 or end < start or end >= archive_bytes:
            raise ValueError("requested byte range is outside the pinned archive")
    merged = merge_ranges(ranges)
    range_value = "bytes=" + ",".join(f"{start}-{end}" for start, end in merged)
    request = urllib.request.Request(
        url,
        headers={"Range": range_value, "If-Match": etag, "User-Agent": USER_AGENT},
    )
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206:
                    raise OSError(f"expected HTTP 206, got {response.status}")
                if response.headers.get("ETag") != etag:
                    raise OSError("BridgeData archive ETag changed")
                content_type = response.headers.get("Content-Type", "")
                content_range = response.headers.get("Content-Range", "")
                body = response.read()
            if len(merged) == 1 and not content_type.lower().startswith("multipart/"):
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                if match is None or tuple(map(int, match.groups()[:2])) != merged[0]:
                    raise OSError("single-range Content-Range did not match request")
                fetched = {merged[0][0]: body}
            else:
                fetched = parse_multipart_ranges(content_type, body)
            expected = {start: end - start + 1 for start, end in merged}
            if set(fetched) != set(expected):
                raise OSError("multi-range response omitted or changed requested ranges")
            if any(len(fetched[start]) != size for start, size in expected.items()):
                raise OSError("multi-range response returned a short interval")
            expanded: dict[int, bytes] = {}
            for original_start, original_end in ranges:
                containing_start = next(
                    start for start, end in merged if start <= original_start <= end
                )
                left = original_start - containing_start
                right = left + original_end - original_start + 1
                expanded[original_start] = fetched[containing_start][left:right]
            return expanded
        except urllib.error.HTTPError as error:
            last_error = error
            if error.code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
            if attempt == 3:
                raise
        time.sleep(2**attempt)
    raise RuntimeError("unreachable range retry exit") from last_error


def extract_language_block(block: bytes, member: dict[str, Any]) -> bytes:
    if len(block) < LOCAL_HEADER.size:
        raise ValueError("local ZIP header block is truncated")
    fields = LOCAL_HEADER.unpack_from(block)
    if fields[0] != LOCAL_SIGNATURE:
        raise ValueError(f"invalid local ZIP signature for {member['name']}")
    flags, method, name_length, extra_length = fields[2], fields[3], fields[-2], fields[-1]
    if flags & 0x0001:
        raise ValueError(f"encrypted language file is not allowed: {member['name']}")
    if method != member["compression_method"]:
        raise ValueError(f"local/central compression mismatch: {member['name']}")
    name_end = LOCAL_HEADER.size + name_length
    start = name_end + extra_length
    end = start + member["compressed_bytes"]
    if end > len(block):
        raise ValueError(f"range block is too short for {member['name']}")
    encoding = "utf-8" if flags & 0x0800 else "cp437"
    local_name = block[LOCAL_HEADER.size : name_end].decode(encoding, errors="strict")
    if local_name != member["name"]:
        raise ValueError(f"local/central member name mismatch: {member['name']}")
    return block[start:end]


def decompress_member(compressed: bytes, member: dict[str, Any]) -> bytes:
    if member["uncompressed_bytes"] > MAX_LANGUAGE_BYTES:
        raise ValueError(f"language file exceeds the {MAX_LANGUAGE_BYTES}-byte cap")
    method = member["compression_method"]
    if method == 0:
        payload = compressed
    elif method == 8:
        payload = zlib.decompress(compressed, -15)
    else:
        raise ValueError(f"unsupported compression method {method}: {member['name']}")
    if len(payload) != member["uncompressed_bytes"]:
        raise ValueError(f"uncompressed length mismatch: {member['name']}")
    if len(payload) > MAX_LANGUAGE_BYTES:
        raise ValueError(f"language file exceeds the {MAX_LANGUAGE_BYTES}-byte cap")
    if binascii.crc32(payload) & 0xFFFFFFFF != int(member["crc32"], 16):
        raise ValueError(f"CRC mismatch: {member['name']}")
    return payload


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.size: dict[str, int] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        self.size.setdefault(value, 1)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]


def load_language_members(index_report_gz: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with gzip.open(index_report_gz, "rt", encoding="utf-8") as source:
        report = json.load(source)
    members = []
    for episode in report["episodes"]:
        member = episode["members"].get("lang.txt")
        if member is not None:
            members.append(
                {
                    "episode": episode["episode"],
                    "session": episode["session"],
                    **member,
                }
            )
    return report, members


def audit_language_content(
    index_report_gz: Path,
    receipt_path: Path,
    output_dir: Path,
    batch_size: int = 128,
    resume_records: Path | None = None,
) -> dict[str, Any]:
    if not 1 <= batch_size <= 192:
        raise ValueError("batch_size must be between 1 and 192")
    if output_dir.exists():
        raise FileExistsError(f"refusing to reuse output directory: {output_dir}")
    source_report, members = load_language_members(index_report_gz)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if source_report["central_directory_sha256"] != receipt["central_directory_sha256"]:
        raise ValueError("index report central-directory hash differs from receipt")
    archive_bytes = receipt["archive_size_bytes"]
    etag = receipt["archive_etag"]
    member_by_name = {member["name"]: member for member in members}
    prior_rows: list[dict[str, Any]] = []
    if resume_records is not None:
        seen_names: set[str] = set()
        for line in resume_records.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            member = member_by_name.get(row.get("member"))
            if member is None or row["member"] in seen_names:
                raise ValueError("resume records contain an unknown or duplicate member")
            if row.get("episode") != member["episode"] or row.get("session") != member["session"]:
                raise ValueError("resume record identity differs from the frozen index")
            if row.get("normalized_sha256") is not None and not re.fullmatch(
                r"[0-9a-f]{64}", row["normalized_sha256"]
            ):
                raise ValueError("resume record contains a malformed normalized hash")
            seen_names.add(row["member"])
            prior_rows.append(row)
    output_dir.mkdir(parents=True)
    record_path = output_dir / "language-content-hashes.jsonl"
    hash_to_sessions: dict[str, set[str]] = defaultdict(set)
    text_counts: dict[str, int] = defaultdict(int)
    total_compressed = sum(x["compressed_bytes"] for x in members)
    max_compressed = max((x["compressed_bytes"] for x in members), default=0)
    max_uncompressed = max((x["uncompressed_bytes"] for x in members), default=0)
    if max_compressed > MAX_LANGUAGE_BYTES or max_uncompressed > MAX_LANGUAGE_BYTES:
        raise ValueError("central directory shows a language file over the configured size cap")
    completed_names = {row["member"] for row in prior_rows}
    pending = [member for member in members if member["name"] not in completed_names]
    empty_count = sum(row.get("normalized_sha256") is None for row in prior_rows)
    for row in prior_rows:
        normalized_hash = row.get("normalized_sha256")
        if normalized_hash is not None:
            hash_to_sessions[normalized_hash].add(row["session"])
            text_counts[normalized_hash] += 1
    completed = len(prior_rows)
    with record_path.open("w", encoding="utf-8", newline="\n") as output:
        for row in prior_rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        for batch_start in range(0, len(pending), batch_size):
            batch = pending[batch_start : batch_start + batch_size]
            ranges = [
                (
                    x["local_header_offset"],
                    min(x["local_header_offset"] + RANGE_BLOCK_BYTES - 1, archive_bytes - 1),
                )
                for x in batch
            ]
            blocks = fetch_ranges(
                ranges,
                url=receipt["archive_url"],
                etag=etag,
                archive_bytes=archive_bytes,
            )
            for member in batch:
                block = blocks[member["local_header_offset"]]
                try:
                    compressed = extract_language_block(block, member)
                except ValueError as error:
                    if "range block is too short" not in str(error):
                        raise
                    # Rare oversized local extra fields: request the complete
                    # member header and payload in a separate exact range.
                    header = block[: LOCAL_HEADER.size]
                    fields = LOCAL_HEADER.unpack(header)
                    required = (
                        LOCAL_HEADER.size + fields[-2] + fields[-1] + member["compressed_bytes"]
                    )
                    full = fetch_ranges(
                        [
                            (
                                member["local_header_offset"],
                                member["local_header_offset"] + required - 1,
                            )
                        ],
                        url=receipt["archive_url"],
                        etag=etag,
                        archive_bytes=archive_bytes,
                    )[member["local_header_offset"]]
                    compressed = extract_language_block(full, member)
                payload = decompress_member(compressed, member)
                text = payload.decode("utf-8-sig", errors="strict")
                normalized = normalize_instruction(text)
                if not normalized:
                    empty_count += 1
                    normalized_hash = None
                else:
                    normalized_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                    hash_to_sessions[normalized_hash].add(member["session"])
                    text_counts[normalized_hash] += 1
                row = {
                    "episode": member["episode"],
                    "session": member["session"],
                    "member": member["name"],
                    "raw_bytes": len(payload),
                    "raw_sha256": hashlib.sha256(payload).hexdigest(),
                    "normalized_sha256": normalized_hash,
                    "normalized_characters": len(normalized),
                    "contains_confidence_line": any(
                        "confidence" in line.casefold() for line in text.splitlines()
                    ),
                }
                output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                completed += 1
            if completed % (batch_size * 10) == 0 or completed == len(members):
                output.flush()
                print(
                    json.dumps({"language_files_validated": completed, "total": len(members)}),
                    flush=True,
                )

    union_find = UnionFind()
    repeated_content_sessions: set[str] = set()
    for sessions in hash_to_sessions.values():
        ordered = sorted(sessions)
        for session in ordered:
            union_find.find(session)
        if len(ordered) > 1:
            repeated_content_sessions.update(ordered)
            for session in ordered[1:]:
                union_find.union(ordered[0], session)
    root_sizes = {
        union_find.find(session): union_find.size[union_find.find(session)]
        for session in union_find.parent
    }
    component_sizes = sorted(root_sizes.values())
    duplicate_hashes = {key: count for key, count in text_counts.items() if count > 1}
    duplicate_cross_session_hashes = {
        key: len(sessions) for key, sessions in hash_to_sessions.items() if len(sessions) > 1
    }
    summary = {
        "schema": "bridgedata-language-content-audit-v1",
        "status": "PASS_BYTES_AND_CRC; CONTENT_OVERLAP_PROFILED",
        "source_url": receipt["archive_url"],
        "source_etag": etag,
        "archive_size_bytes": archive_bytes,
        "central_directory_sha256": receipt["central_directory_sha256"],
        "central_directory_report_gzip_sha256": hashlib.sha256(
            index_report_gz.read_bytes()
        ).hexdigest(),
        "language_member_count": len(members),
        "language_members_validated": completed,
        "resumed_record_count": len(prior_rows),
        "resumed_records_path": str(resume_records) if resume_records is not None else None,
        "compressed_payload_bytes_requested": total_compressed,
        "range_block_bytes_per_member": RANGE_BLOCK_BYTES,
        "http_range_batch_size": batch_size,
        "normalization": (
            "remove lines containing 'confidence' case-insensitively; NFC; casefold; "
            "collapse whitespace"
        ),
        "empty_after_normalization": empty_count,
        "unique_nonempty_normalized_contents": len(text_counts),
        "duplicate_normalized_content_groups": len(duplicate_hashes),
        "records_in_duplicate_groups": sum(duplicate_hashes.values()),
        "cross_session_duplicate_content_groups": len(duplicate_cross_session_hashes),
        "sessions_with_nonempty_normalized_content": len(union_find.parent),
        "sessions_in_cross_session_duplicate_groups": len(repeated_content_sessions),
        "session_content_component_count": len(component_sizes),
        "singleton_session_content_component_count": sum(size == 1 for size in component_sizes),
        "multi_session_content_component_count": sum(size > 1 for size in component_sizes),
        "session_content_component_sizes": {
            "min": min(component_sizes, default=0),
            "median": statistics.median(component_sizes) if component_sizes else 0,
            "p90": component_sizes[int(0.9 * (len(component_sizes) - 1))] if component_sizes else 0,
            "max": max(component_sizes, default=0),
        },
        "largest_cross_session_duplicate_groups": [
            {"normalized_sha256": key, "distinct_sessions": count}
            for key, count in sorted(
                duplicate_cross_session_hashes.items(), key=lambda item: (-item[1], item[0])
            )[:20]
        ],
        "language_hash_records_path": str(record_path),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index_report_gz", type=Path)
    parser.add_argument("download_receipt", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--resume-records", type=Path)
    args = parser.parse_args()
    audit_language_content(
        args.index_report_gz,
        args.download_receipt,
        args.output_dir,
        args.batch_size,
        args.resume_records,
    )


if __name__ == "__main__":
    main()
