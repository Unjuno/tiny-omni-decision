"""Summarize MAVD target coverage by parent recording and site.

This audit intentionally uses targets and source IDs only; predictions are ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

PARENT_PATTERN = re.compile(r"^(?P<location>.+)_(?P<recording>\d+)_(?P<clip>\d+)$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_predictions(path: Path, condition: str = "joint_single") -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON at line {line_number}") from error
        if row.get("condition") == condition:
            rows.append(row)

    if not rows:
        raise ValueError(f"No rows found for condition {condition!r}")

    clips: dict[str, dict[str, Any]] = {}
    seen_samples: set[str] = set()
    for row in rows:
        clip_id = row.get("clip_id")
        sample_id = row.get("sample_id")
        candidate = row.get("candidate")
        site = row.get("group_id")
        values = (clip_id, sample_id, candidate, site)
        if not all(isinstance(value, str) and value for value in values):
            raise ValueError("Rows require non-empty clip_id, sample_id, candidate, and group_id")
        if sample_id in seen_samples:
            raise ValueError(f"Duplicate sample_id in selected condition: {sample_id}")
        seen_samples.add(sample_id)
        match = PARENT_PATTERN.fullmatch(clip_id)
        if match is None:
            raise ValueError(f"Unexpected MAVD clip_id format: {clip_id}")
        parent_id = f"{match['location']}_{match['recording']}"
        target = row.get("target")
        if target not in (0, 1, False, True):
            raise ValueError(f"Target must be binary for {sample_id}")
        clip = clips.setdefault(clip_id, {"parent_id": parent_id, "site": site, "targets": {}})
        if clip["parent_id"] != parent_id or clip["site"] != site:
            raise ValueError(f"Clip has inconsistent source identity: {clip_id}")
        if candidate in clip["targets"]:
            raise ValueError(f"Duplicate candidate target for clip: {clip_id}/{candidate}")
        clip["targets"][candidate] = int(target)

    candidate_names = sorted(
        {candidate for clip in clips.values() for candidate in clip["targets"]}
    )
    if not candidate_names:
        raise ValueError("No candidates found")
    expected = set(candidate_names)
    for clip_id, clip in clips.items():
        if set(clip["targets"]) != expected:
            raise ValueError(f"Incomplete candidate set for clip: {clip_id}")

    parents: dict[str, dict[str, Any]] = {}
    for clip in clips.values():
        parent = parents.setdefault(
            clip["parent_id"],
            {"site": clip["site"], "clip_count": 0, "positive_clips": Counter()},
        )
        if parent["site"] != clip["site"]:
            raise ValueError(f"Parent recording maps to multiple sites: {clip['parent_id']}")
        parent["clip_count"] += 1
        for candidate, target in clip["targets"].items():
            parent["positive_clips"][candidate] += target

    sites: dict[str, dict[str, Any]] = {}
    for parent in parents.values():
        site = sites.setdefault(
            parent["site"],
            {
                "parent_recordings": 0,
                "clip_count": 0,
                "positive_clip_counts": Counter(),
                "positive_parent_counts": Counter(),
            },
        )
        site["parent_recordings"] += 1
        site["clip_count"] += parent["clip_count"]
        for candidate in candidate_names:
            positive_count = parent["positive_clips"][candidate]
            site["positive_clip_counts"][candidate] += positive_count
            site["positive_parent_counts"][candidate] += int(positive_count > 0)

    candidate_summary = {}
    for candidate in candidate_names:
        positive_clips = sum(parent["positive_clips"][candidate] for parent in parents.values())
        positive_parents = sum(
            parent["positive_clips"][candidate] > 0 for parent in parents.values()
        )
        candidate_summary[candidate] = {
            "positive_clips": positive_clips,
            "negative_clips": len(clips) - positive_clips,
            "positive_parent_recordings": positive_parents,
            "zero_positive_parent_recordings": len(parents) - positive_parents,
        }

    return {
        "schema_version": 1,
        "purpose": "source-level target coverage audit; no predictions or model scores used",
        "input_file_sha256": sha256_file(path),
        "audit_script_sha256": sha256_file(Path(__file__)),
        "selected_condition": condition,
        "decision_rows": len(rows),
        "unique_clips": len(clips),
        "unique_parent_recordings": len(parents),
        "unique_sites": len(sites),
        "candidate_summary": candidate_summary,
        "site_summary": {
            site: {
                "parent_recordings": value["parent_recordings"],
                "clip_count": value["clip_count"],
                "candidates": {
                    candidate: {
                        "positive_clips": value["positive_clip_counts"][candidate],
                        "positive_parent_recordings": value["positive_parent_counts"][candidate],
                    }
                    for candidate in candidate_names
                },
            }
            for site, value in sorted(sites.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--condition", default="joint_single")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize_predictions(args.predictions, args.condition)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
