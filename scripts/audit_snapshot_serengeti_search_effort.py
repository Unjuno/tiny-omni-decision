"""Summarize Snapshot Serengeti camera operation intervals without reading labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import date
from pathlib import Path


def summarize_search_effort(rows: Iterable[dict[str, str]]) -> dict[str, object]:
    by_site: dict[str, list[tuple[date, date]]] = defaultdict(list)
    interval_count = 0
    short_interval_count = 0

    for row in rows:
        site = row.get("Site ID", "").strip()
        if not site:
            raise ValueError("Site ID must not be empty")
        start = date.fromisoformat(row["Start date"])
        end = date.fromisoformat(row["End date"])
        if end < start:
            raise ValueError(f"End date precedes start date for site {site}")
        by_site[site].append((start, end))
        interval_count += 1
        short_interval_count += (end - start).days < 7

    if not by_site:
        raise ValueError("search_effort must contain at least one camera interval")

    all_intervals = [interval for intervals in by_site.values() for interval in intervals]
    sites = list(by_site.items())
    overlapping_site_pairs = 0
    for index, (_, first_intervals) in enumerate(sites):
        for _, second_intervals in sites[index + 1 :]:
            if any(
                max(first_start, second_start) <= min(first_end, second_end)
                for first_start, first_end in first_intervals
                for second_start, second_end in second_intervals
            ):
                overlapping_site_pairs += 1

    return {
        "interval_rows": interval_count,
        "unique_site_ids": len(by_site),
        "date_min": min(start for start, _ in all_intervals).isoformat(),
        "date_max": max(end for _, end in all_intervals).isoformat(),
        "intervals_per_site": dict(sorted(Counter(map(len, by_site.values())).items())),
        "exact_duplicate_intervals": sum(
            len(intervals) - len(set(intervals)) for intervals in by_site.values()
        ),
        "intervals_shorter_than_7_days": short_interval_count,
        "unique_start_end_pairs": len(set(all_intervals)),
        "site_pairs_with_any_temporal_overlap": overlapping_site_pairs,
        "possible_site_pairs": len(by_site) * (len(by_site) - 1) // 2,
        "labels_or_media_read": False,
    }


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-md5", default="27cb42f3feaa0642b17cbde24ba15fbd"
    )
    args = parser.parse_args()
    observed_md5 = file_hash(args.csv_path, "md5")
    if observed_md5 != args.expected_md5:
        raise SystemExit(f"Pinned MD5 mismatch: {observed_md5}")
    with args.csv_path.open(encoding="utf-8-sig", newline="") as stream:
        summary = summarize_search_effort(csv.DictReader(stream))
    summary["source_md5"] = observed_md5
    summary["source_sha256"] = file_hash(args.csv_path, "sha256")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
