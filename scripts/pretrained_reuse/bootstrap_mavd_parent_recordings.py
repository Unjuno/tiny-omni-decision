"""Paired parent-recording bootstrap for the saved MAVD site-held-out predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

CONDITIONS = ("audio_only", "video_only", "joint_single", "joint_aux")
PAIRS = (
    ("joint_single", "audio_only"),
    ("joint_single", "video_only"),
    ("joint_aux", "joint_single"),
)


def _read_rows(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return rows, hashlib.sha256(raw).hexdigest()


def _paired_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    by_condition: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        condition = row["condition"]
        if condition in CONDITIONS:
            sample_id = row["sample_id"]
            if sample_id in by_condition[condition]:
                raise ValueError(f"duplicate {condition} prediction for {sample_id}")
            by_condition[condition][sample_id] = row

    expected = set(by_condition["joint_single"])
    if len(expected) != 2160:
        raise ValueError(f"expected 2160 paired decision IDs, got {len(expected)}")
    for condition in CONDITIONS:
        if set(by_condition[condition]) != expected:
            raise ValueError(f"sample IDs differ for condition {condition}")
        for sample_id, reference in by_condition["joint_single"].items():
            row = by_condition[condition][sample_id]
            if row["target"] != reference["target"]:
                raise ValueError(f"target differs for {condition}/{sample_id}")
            if row["clip_id"] != reference["clip_id"] or row["group_id"] != reference["group_id"]:
                raise ValueError(f"group metadata differs for {condition}/{sample_id}")
            # MAVD IDs encode the parent recording as all but the final clip-window index.
            parent = str(row["clip_id"]).rsplit("_", maxsplit=1)[0]
            if not parent or parent == row["clip_id"]:
                raise ValueError(f"clip ID lacks a final window index: {row['clip_id']}")
            row["parent_recording_id"] = parent
    parents = {row["parent_recording_id"] for row in by_condition["joint_single"].values()}
    if len(parents) != 19:
        raise ValueError(f"expected 19 parent recordings, got {len(parents)}")
    return by_condition


def _macro_metrics(rows: list[dict[str, Any]], weights: np.ndarray) -> dict[str, float]:
    candidates = sorted({row["candidate"] for row in rows})
    target = np.asarray([row["target"] for row in rows], dtype=np.float64)
    probability = np.clip(
        np.asarray([row["probability_yes"] for row in rows], dtype=np.float64), 1e-7, 1 - 1e-7
    )
    prediction = (probability >= 0.5).astype(np.float64)
    per_candidate: dict[str, dict[str, float]] = {}
    for candidate in candidates:
        mask = np.asarray([row["candidate"] == candidate for row in rows])
        local_weights = weights[mask]
        total = local_weights.sum()
        if total <= 0:
            raise ValueError("bootstrap replicate omitted a candidate")
        y = target[mask]
        p = probability[mask]
        pred = prediction[mask]
        per_candidate[candidate] = {
            "accuracy": float(np.sum(local_weights * (pred == y)) / total),
            "nll": float(
                np.sum(local_weights * (-(y * np.log(p) + (1 - y) * np.log(1 - p)))) / total
            ),
            "brier": float(np.sum(local_weights * (p - y) ** 2) / total),
        }
    return {
        metric: float(np.mean([values[metric] for values in per_candidate.values()]))
        for metric in ("accuracy", "nll", "brier")
    }


def parent_bootstrap(
    rows_by_condition: dict[str, dict[str, dict[str, Any]]],
    *,
    replicates: int = 10_000,
    seed: int = 17,
) -> dict[str, Any]:
    ordered_ids = sorted(rows_by_condition["joint_single"])
    reference = [rows_by_condition["joint_single"][sample_id] for sample_id in ordered_ids]
    parent_ids = sorted({row["parent_recording_id"] for row in reference})
    row_parent_indices = np.asarray(
        [parent_ids.index(row["parent_recording_id"]) for row in reference]
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(parent_ids), size=(replicates, len(parent_ids)))
    cluster_counts = np.zeros((replicates, len(parent_ids)), dtype=np.float64)
    for index in range(replicates):
        cluster_counts[index] = np.bincount(draws[index], minlength=len(parent_ids))
    row_weights = cluster_counts[:, row_parent_indices]

    comparisons: dict[str, Any] = {}
    for left, right in PAIRS:
        left_rows = [rows_by_condition[left][sample_id] for sample_id in ordered_ids]
        right_rows = [rows_by_condition[right][sample_id] for sample_id in ordered_ids]
        point_left = _macro_metrics(left_rows, np.ones(len(ordered_ids)))
        point_right = _macro_metrics(right_rows, np.ones(len(ordered_ids)))
        diffs: dict[str, list[float]] = {name: [] for name in point_left}
        for weights in row_weights:
            m_left = _macro_metrics(left_rows, weights)
            m_right = _macro_metrics(right_rows, weights)
            for metric in diffs:
                diffs[metric].append(m_left[metric] - m_right[metric])
        comparisons[f"{left}_minus_{right}"] = {
            "point_difference": {
                metric: point_left[metric] - point_right[metric] for metric in diffs
            },
            "percentile_95_interval": {
                metric: [float(x) for x in np.quantile(values, [0.025, 0.975])]
                for metric, values in diffs.items()
            },
        }
    return {
        "method": "paired percentile bootstrap resampling 19 parent recordings with replacement",
        "replicates": replicates,
        "seed": seed,
        "parent_recording_count": len(parent_ids),
        "clip_count": len({row["clip_id"] for row in reference}),
        "decision_count": len(reference),
        "parent_recording_ids": parent_ids,
        "comparisons": comparisons,
        "limits": [
            "Development cross-validation predictions; not a blind evaluation.",
            "Only 19 parent recordings and four sites, so percentile intervals are descriptive.",
            "Intervals do not account for checkpoint or architecture selection "
            "outside this fixed pilot.",
            "The bootstrap estimates parent-recording sampling variability, not label correctness.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    rows, input_hash = _read_rows(args.predictions)
    paired = _paired_rows(rows)
    result = parent_bootstrap(paired, replicates=args.replicates, seed=args.seed)
    result["predictions_sha256"] = input_hash
    result["source_predictions"] = str(args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
