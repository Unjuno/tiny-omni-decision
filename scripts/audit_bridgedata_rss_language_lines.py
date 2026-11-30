"""Profile RSS language-line structure from a pinned BridgeData ZIP index."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.audit_bridgedata_language_content import (
    decompress_member,
    fetch_ranges,
    load_language_members,
    normalize_instruction,
)
from scripts.audit_bridgedata_rss_payloads import parse_local_header


def language_line_profile(text: str) -> dict[str, Any]:
    """Separate task lines from confidence metadata without merging candidates."""
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    confidence_lines = [line for line in raw_lines if "confidence" in line.casefold()]
    task_lines = [line for line in raw_lines if "confidence" not in line.casefold()]
    normalized_lines = [
        " ".join(unicodedata.normalize("NFC", line).casefold().split())
        for line in task_lines
    ]
    return {
        "raw_nonempty_line_count": len(raw_lines),
        "task_line_count": len(task_lines),
        "confidence_line_count": len(confidence_lines),
        "task_line_hashes": [
            hashlib.sha256(line.encode("utf-8")).hexdigest() for line in normalized_lines
        ],
        "combined_normalized_hash": hashlib.sha256(
            normalize_instruction(text).encode("utf-8")
        ).hexdigest()
        if task_lines
        else None,
    }


def audit_rss_language_lines(
    index_report_gz: Path, receipt_path: Path, output_dir: Path, batch_size: int = 128
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to reuse output directory: {output_dir}")
    if not 1 <= batch_size <= 192:
        raise ValueError("batch_size must be between 1 and 192")
    report, all_members = load_language_members(index_report_gz)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if report["central_directory_sha256"] != receipt["central_directory_sha256"]:
        raise ValueError("index report central-directory hash differs from receipt")
    members = [
        row
        for row in all_members
        if row["episode"].startswith("raw/rss/")
    ]
    if not members:
        raise ValueError("pinned index has no RSS language members")
    output_dir.mkdir(parents=True)
    headers: dict[int, dict[str, int]] = {}
    for start in range(0, len(members), batch_size):
        batch = members[start : start + batch_size]
        blocks = fetch_ranges(
            [
                (
                    row["local_header_offset"],
                    min(row["local_header_offset"] + 511, receipt["archive_size_bytes"] - 1),
                )
                for row in batch
            ],
            url=receipt["archive_url"],
            etag=receipt["archive_etag"],
            archive_bytes=receipt["archive_size_bytes"],
        )
        for row in batch:
            headers[row["local_header_offset"]] = parse_local_header(
                blocks[row["local_header_offset"]], row["name"], row["compression_method"]
            )

    rows: list[dict[str, Any]] = []
    for start in range(0, len(members), batch_size):
        batch = members[start : start + batch_size]
        ranges = [
            (
                row["local_header_offset"] + headers[row["local_header_offset"]]["header_bytes"],
                row["local_header_offset"]
                + headers[row["local_header_offset"]]["header_bytes"]
                + row["compressed_bytes"]
                - 1,
            )
            for row in batch
        ]
        blocks = fetch_ranges(
            ranges,
            url=receipt["archive_url"],
            etag=receipt["archive_etag"],
            archive_bytes=receipt["archive_size_bytes"],
        )
        for row, (payload_start, _) in zip(batch, ranges, strict=True):
            compressed = blocks[payload_start]
            raw = decompress_member(compressed, row).decode("utf-8-sig", errors="strict")
            profile = language_line_profile(raw)
            env = row["episode"].split("/")[2]
            rows.append(
                {
                    "episode": row["episode"],
                    "session": row["session"],
                    "environment": env,
                    "member": row["name"],
                    "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                    **profile,
                }
            )

    if len({row["episode"] for row in rows}) != len(rows):
        raise ValueError("duplicate RSS episode language members")
    by_env: dict[str, dict[str, Any]] = {}
    for env in sorted({row["environment"] for row in rows}):
        subset = [row for row in rows if row["environment"] == env]
        task_counts = Counter(row["task_line_count"] for row in subset)
        by_env[env] = {
            "episodes": len(subset),
            "unique_sessions": len({row["session"] for row in subset}),
            "task_line_count_distribution": {
                str(k): task_counts[k] for k in sorted(task_counts)
            },
            "episodes_with_confidence_metadata": sum(
                row["confidence_line_count"] > 0 for row in subset
            ),
            "unique_individual_task_line_hashes": len(
                {
                    digest
                    for row in subset
                    for digest in row["task_line_hashes"]
                }
            ),
        }

    records_path = output_dir / "rss-language-lines.jsonl"
    records_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    distribution = Counter(row["task_line_count"] for row in rows)
    result = {
        "schema": "bridgedata-rss-language-line-profile-v1",
        "status": "PASS_BYTES_CRC_UTF8; LINE_STRUCTURE_PROFILED",
        "source": {
            "url": receipt["archive_url"],
            "etag": receipt["archive_etag"],
            "central_directory_sha256": receipt["central_directory_sha256"],
        },
        "normalization": (
            "remove lines containing confidence case-insensitively for task count; "
            "per-line NFC/casefold/collapsed whitespace hashes; candidate lines are "
            "not joined for annotation decisions"
        ),
        "episodes": len(rows),
        "unique_sessions": len({row["session"] for row in rows}),
        "task_line_count_distribution": {
            str(k): distribution[k] for k in sorted(distribution)
        },
        "episodes_with_confidence_metadata": sum(
            row["confidence_line_count"] > 0 for row in rows
        ),
        "unique_individual_task_line_hashes": len(
            {digest for row in rows for digest in row["task_line_hashes"]}
        ),
        "by_environment": by_env,
        "interpretation": (
            "Text-only structure and exact normalized line reuse profile; does not "
            "establish semantic correctness or candidate-to-action alignment."
        ),
        "records_path": str(records_path),
        "records_sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
    }
    result_path = output_dir / "summary.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index_report_gz", type=Path)
    parser.add_argument("download_receipt", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    result = audit_rss_language_lines(
        args.index_report_gz, args.download_receipt, args.output_dir, args.batch_size
    )
    print(json.dumps({k: result[k] for k in (
        "status", "episodes", "unique_sessions", "task_line_count_distribution",
        "episodes_with_confidence_metadata", "unique_individual_task_line_hashes",
        "by_environment", "records_sha256",
    )}, indent=2))


if __name__ == "__main__":
    main()
