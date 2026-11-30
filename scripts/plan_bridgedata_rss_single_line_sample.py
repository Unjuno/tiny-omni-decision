"""Freeze a deterministic, session/text-unique RSS single-line review sample."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path
from typing import Any


def select_single_line_sample(
    line_rows: list[dict[str, Any]],
    indexed_episodes: dict[str, dict[str, Any]],
    *,
    seed: int = 61,
    sample_count: int = 32,
) -> list[dict[str, Any]]:
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    candidates: list[dict[str, Any]] = []
    for row in line_rows:
        if row.get("task_line_count") != 1:
            continue
        episode = indexed_episodes.get(row.get("episode", ""))
        if episode is None:
            raise ValueError(f"language record is absent from frozen index: {row.get('episode')}")
        if not row["episode"].startswith("raw/rss/toykitchen6/"):
            raise ValueError("single-task-line record escaped the audited toykitchen6 cohort")
        if not {"lang.txt", "obs_dict.pkl", "policy_out.pkl"} <= set(episode["members"]):
            continue
        if episode["frame_count"] < 3:
            continue
        candidates.append(
            {
                "episode": row["episode"],
                "session": row["session"],
                "task_line_hash": row["task_line_hashes"][0],
                "normalized_instruction_hash": row["combined_normalized_hash"],
                "frame_count": episode["frame_count"],
                "members": episode["members"],
                "frames": episode["frames"],
            }
        )

    candidates.sort(key=lambda item: item["episode"])
    random.Random(seed).shuffle(candidates)
    selected: list[dict[str, Any]] = []
    sessions: set[str] = set()
    instructions: set[str] = set()
    for item in candidates:
        if item["session"] in sessions or item["normalized_instruction_hash"] in instructions:
            continue
        item["sample_id"] = f"solo-{len(selected):03d}"
        selected.append(item)
        sessions.add(item["session"])
        instructions.add(item["normalized_instruction_hash"])
        if len(selected) == sample_count:
            break
    if len(selected) != sample_count:
        raise ValueError(
            f"requested {sample_count} unique single-line samples, found {len(selected)}"
        )
    return selected


def build_plan(
    records_path: Path,
    index_report_gz: Path,
    *,
    seed: int = 61,
    sample_count: int = 32,
) -> dict[str, Any]:
    line_rows = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with gzip.open(index_report_gz, "rt", encoding="utf-8") as source:
        index = json.load(source)
    indexed = {row["episode"]: row for row in index["episodes"]}
    selected = select_single_line_sample(
        line_rows, indexed, seed=seed, sample_count=sample_count
    )
    return {
        "schema": "bridgedata-rss-single-line-review-plan-v1",
        "seed": seed,
        "selection": (
            "one task line after confidence metadata removal; unique session and exact normalized "
            "instruction"
        ),
        "sample_count": len(selected),
        "source": {
            "line_records_sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
            "central_directory_sha256": index["central_directory_sha256"],
        },
        "selected": selected,
        "interpretation": (
            "Review plan only; one task line does not certify visual/action correctness or form "
            "a train/validation split."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("line_records", type=Path)
    parser.add_argument("index_report_gz", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--sample-count", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite sample plan: {args.output}")
    result = build_plan(
        args.line_records,
        args.index_report_gz,
        seed=args.seed,
        sample_count=args.sample_count,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {key: result[key] for key in ("schema", "seed", "sample_count", "source")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
