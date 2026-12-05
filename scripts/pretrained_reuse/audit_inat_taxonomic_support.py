"""Count observer-group support after deterministic iNaturalist taxon aggregation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} must contain JSON objects")
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_support(
    train_path: Path, validation_path: Path, taxa_path: Path
) -> dict[str, Any]:
    rows_by_split = {
        "train": _read_jsonl(train_path),
        "validation": _read_jsonl(validation_path),
    }
    taxa_rows = _read_jsonl(taxa_path)
    taxa: dict[int, dict[str, Any]] = {}
    for taxon in taxa_rows:
        taxon_id = int(taxon["id"])
        if taxon_id in taxa:
            raise ValueError(f"duplicate taxon metadata ID: {taxon_id}")
        taxa[taxon_id] = taxon

    observation_ids: set[str] = set()
    groups_by_split: dict[str, set[str]] = {"train": set(), "validation": set()}
    for split, rows in rows_by_split.items():
        for row in rows:
            if row.get("split") != split:
                raise ValueError(f"{split} manifest contains row for {row.get('split')!r}")
            observation_id = str(row["observation_id"])
            if observation_id in observation_ids:
                raise ValueError(f"duplicate observation ID: {observation_id}")
            observation_ids.add(observation_id)
            group_id = str(row["observer_group_sha256"])
            if not group_id:
                raise ValueError("observer_group_sha256 cannot be empty")
            groups_by_split[split].add(group_id)
            taxon_id = int(row["taxon_id"])
            if taxon_id not in taxa:
                raise ValueError(f"missing taxon metadata ID: {taxon_id}")

    group_overlap = sorted(groups_by_split["train"] & groups_by_split["validation"])
    if group_overlap:
        raise ValueError(f"observer groups cross splits: {len(group_overlap)}")

    rank_summaries: dict[str, Any] = {}
    for rank in ("class", "order", "family"):
        counts: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "train_rows": 0,
                "validation_rows": 0,
                "train_groups": set(),
                "validation_groups": set(),
            }
        )
        for split, rows in rows_by_split.items():
            for row in rows:
                taxon = taxa[int(row["taxon_id"])]
                candidate_ids = [int(taxon["id"]), *map(int, taxon.get("ancestor_ids", []))]
                rank_labels = {
                    str(taxa[candidate_id]["name"])
                    for candidate_id in candidate_ids
                    if candidate_id in taxa and taxa[candidate_id].get("rank") == rank
                }
                if len(rank_labels) != 1:
                    raise ValueError(
                        f"expected exactly one {rank} label for taxon {taxon['id']}; "
                        f"found {sorted(rank_labels)}"
                    )
                label = rank_labels.pop()
                counts[label][f"{split}_rows"] += 1
                counts[label][f"{split}_groups"].add(str(row["observer_group_sha256"]))

        labels = []
        for label, count in counts.items():
            labels.append(
                {
                    "label": label,
                    "train_rows": count["train_rows"],
                    "validation_rows": count["validation_rows"],
                    "train_groups": len(count["train_groups"]),
                    "validation_groups": len(count["validation_groups"]),
                }
            )
        labels.sort(
            key=lambda item: (
                min(item["train_groups"], item["validation_groups"]),
                item["train_groups"] + item["validation_groups"],
                item["label"],
            ),
            reverse=True,
        )
        rank_summaries[rank] = {
            "label_count": len(labels),
            "labels_with_at_least_5_groups_in_each_split": sum(
                row["train_groups"] >= 5 and row["validation_groups"] >= 5
                for row in labels
            ),
            "labels_with_at_least_10_groups_in_each_split": sum(
                row["train_groups"] >= 10 and row["validation_groups"] >= 10
                for row in labels
            ),
            "labels_with_at_least_20_groups_in_each_split": sum(
                row["train_groups"] >= 20 and row["validation_groups"] >= 20
                for row in labels
            ),
            "labels": labels,
        }

    return {
        "schema_version": 1,
        "train_rows": len(rows_by_split["train"]),
        "validation_rows": len(rows_by_split["validation"]),
        "unique_observations": len(observation_ids),
        "unique_train_observer_groups": len(groups_by_split["train"]),
        "unique_validation_observer_groups": len(groups_by_split["validation"]),
        "cross_split_observer_group_overlap": 0,
        "input_sha256": {
            "train": _sha256(train_path),
            "validation": _sha256(validation_path),
            "taxa": _sha256(taxa_path),
        },
        "ranks": rank_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--taxa", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize_support(args.train, args.validation, args.taxa)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "rank_counts": {
        rank: {
            "labels": summary["label_count"],
            "labels_with_5_groups_each": summary[
                "labels_with_at_least_5_groups_in_each_split"
            ],
            "labels_with_10_groups_each": summary[
                "labels_with_at_least_10_groups_in_each_split"
            ],
            "labels_with_20_groups_each": summary[
                "labels_with_at_least_20_groups_in_each_split"
            ],
        }
        for rank, summary in result["ranks"].items()
    }}, sort_keys=True))


if __name__ == "__main__":
    main()
