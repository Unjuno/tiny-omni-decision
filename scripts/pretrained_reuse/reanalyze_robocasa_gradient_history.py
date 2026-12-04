"""Summarize saved RoboCasa multi-task shared-trunk gradient snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_history(rows: list[dict]) -> dict:
    snapshots = [row for row in rows if row.get("gradient_conflict") is not None]
    if not snapshots:
        raise ValueError("history contains no saved gradient-conflict snapshots")

    expected_pairs = sorted(snapshots[0]["gradient_conflict"]["gradient_cosines"])
    pair_summaries = {}
    for pair in expected_pairs:
        values = [row["gradient_conflict"]["gradient_cosines"].get(pair) for row in snapshots]
        if any(value is None for value in values):
            raise ValueError(f"gradient snapshot is missing cosine {pair}")
        pair_summaries[pair] = {
            "mean_cosine": fmean(values),
            "negative_snapshot_count": sum(value < 0 for value in values),
            "snapshot_count": len(values),
            "values": values,
        }

    objective_names = sorted(snapshots[0]["gradient_conflict"]["gradient_norms"])
    norm_summaries = {
        name: {
            "mean_norm": fmean(
                row["gradient_conflict"]["gradient_norms"][name] for row in snapshots
            ),
            "values": [row["gradient_conflict"]["gradient_norms"][name] for row in snapshots],
        }
        for name in objective_names
    }
    return {
        "snapshot_epochs": [row["epoch"] for row in snapshots],
        "snapshot_count": len(snapshots),
        "pairwise_cosines": pair_summaries,
        "shared_gradient_norms": norm_summaries,
        "limitations": [
            "One saved first-minibatch snapshot per selected epoch; not a batch- or "
            "group-level estimate.",
            "Snapshots come from one seed and the validation-selected training run.",
            "Cosine values are descriptive and do not establish that PCGrad or "
            "another optimizer helps.",
        ],
    }


def build_receipt(
    history_path: Path, config_path: Path | None = None, checkpoint_path: Path | None = None
) -> dict:
    rows = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    receipt = {
        "schema_version": 1,
        "source_history_path": str(history_path.resolve()),
        "source_history_sha256": sha256_file(history_path),
        "source_history_rows": len(rows),
        **summarize_history(rows),
    }
    if config_path is not None:
        receipt["source_config_sha256"] = sha256_file(config_path)
    if checkpoint_path is not None:
        receipt["source_best_checkpoint_sha256"] = sha256_file(checkpoint_path)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = build_receipt(args.history, args.config, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
