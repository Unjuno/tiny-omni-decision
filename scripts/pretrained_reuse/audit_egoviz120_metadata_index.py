"""Create a label-blind, group-first split receipt from the EgoViz index."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

IDENTITY_COLUMNS = ("chunk_id", "group_id", "sequence_id", "mcap_bytes")
DEFAULT_HF_CARD_REVISION = "7a84ecd3411b9f219b02f273c438f1ea12d74f52"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def assign_group_splits(
    rows: list[dict[str, Any]], *, seed: int = 17
) -> tuple[dict[str, str], dict[str, str]]:
    """Assign whole session/sequence components to fixed 70/15/15 splits."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not rows:
        raise ValueError("index has no rows")

    chunk_ids: set[str] = set()
    groups_by_sequence: dict[str, set[str]] = defaultdict(set)
    group_ids: set[str] = set()
    for row in rows:
        chunk_id = row.get("chunk_id")
        group_id = row.get("group_id")
        sequence_id = row.get("sequence_id")
        mcap_bytes = row.get("mcap_bytes")
        if not all(isinstance(value, str) and value for value in (chunk_id, group_id, sequence_id)):
            raise ValueError("chunk_id, group_id, and sequence_id must be non-empty strings")
        if chunk_id in chunk_ids:
            raise ValueError(f"duplicate chunk_id: {chunk_id}")
        if not isinstance(mcap_bytes, int) or mcap_bytes < 0:
            raise ValueError(f"invalid mcap_bytes for {chunk_id}")
        chunk_ids.add(chunk_id)
        group_ids.add(group_id)
        groups_by_sequence[sequence_id].add(group_id)

    parents = {group_id: group_id for group_id in group_ids}

    def find(group_id: str) -> str:
        parent = parents[group_id]
        if parent != group_id:
            parents[group_id] = find(parent)
        return parents[group_id]

    def union(first: str, second: str) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            lower, upper = sorted((first_root, second_root))
            parents[upper] = lower

    for groups in groups_by_sequence.values():
        ordered_groups = sorted(groups)
        for group_id in ordered_groups[1:]:
            union(ordered_groups[0], group_id)

    components: dict[str, set[str]] = defaultdict(set)
    for group_id in group_ids:
        components[find(group_id)].add(group_id)

    split_by_root: dict[str, str] = {}
    for root, component_groups in components.items():
        key = "\n".join(sorted(component_groups))
        digest = hashlib.sha256(f"seed{seed}\0{key}".encode()).digest()
        point = int.from_bytes(digest[:8], "big") / 2**64
        split_by_root[root] = (
            "train" if point < 0.70 else "validation" if point < 0.85 else "sealed_audit"
        )

    group_splits = {group_id: split_by_root[find(group_id)] for group_id in group_ids}
    chunk_splits = {row["chunk_id"]: group_splits[row["group_id"]] for row in rows}
    return chunk_splits, group_splits


def build_receipts(
    index_path: Path,
    *,
    expected_sha256: str,
    seed: int = 17,
    hf_card_revision: str = DEFAULT_HF_CARD_REVISION,
) -> tuple[dict[str, Any], dict[str, Any]]:
    actual_sha256 = sha256_file(index_path)
    if actual_sha256 != expected_sha256.lower():
        raise ValueError(
            f"index SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )

    import pyarrow.parquet as pq

    table = pq.read_table(index_path, columns=list(IDENTITY_COLUMNS))
    rows = table.to_pylist()
    chunk_splits, group_splits = assign_group_splits(rows, seed=seed)

    sequence_splits: dict[str, set[str]] = defaultdict(set)
    summary: dict[str, dict[str, Any]] = {
        split: {"clips": 0, "groups": set(), "sequences": set(), "mcap_bytes": 0, "chunk_ids": []}
        for split in ("train", "validation", "sealed_audit")
    }
    assignments = []
    for row in rows:
        split = chunk_splits[row["chunk_id"]]
        item = summary[split]
        item["clips"] += 1
        item["groups"].add(row["group_id"])
        item["sequences"].add(row["sequence_id"])
        item["mcap_bytes"] += row["mcap_bytes"]
        item["chunk_ids"].append(row["chunk_id"])
        sequence_splits[row["sequence_id"]].add(split)
        assignments.append(
            {"chunk_id": row["chunk_id"], "group_id": row["group_id"], "split": split}
        )

    if any(len(splits) != 1 for splits in sequence_splits.values()):
        raise ValueError("a sequence crosses splits")
    if any(
        len({chunk_splits[row["chunk_id"]] for row in rows if row["group_id"] == group_id}) != 1
        for group_id in group_splits
    ):
        raise ValueError("a capture group crosses splits")

    split_summary = {}
    for split, item in summary.items():
        chunk_ids = sorted(item.pop("chunk_ids"))
        split_summary[split] = {
            "clips": item["clips"],
            "groups": len(item["groups"]),
            "sequences": len(item["sequences"]),
            "mcap_bytes": item["mcap_bytes"],
            "sorted_chunk_ids_sha256": hashlib.sha256(
                ("\n".join(chunk_ids) + "\n").encode("utf-8")
            ).hexdigest(),
        }

    assignments.sort(key=lambda item: item["chunk_id"])
    assignment_receipt = {
        "dataset": "humaidtech/EgoViz-120",
        "hf_card_revision": hf_card_revision,
        "source_index_sha256": actual_sha256,
        "seed": seed,
        "assignments": assignments,
    }
    receipt = {
        "dataset": "humaidtech/EgoViz-120",
        "hf_card_revision": hf_card_revision,
        "source_index_sha256": actual_sha256,
        "source_index_bytes": index_path.stat().st_size,
        "columns_read": list(IDENTITY_COLUMNS),
        "labels_loaded": False,
        "media_loaded": False,
        "seed": seed,
        "split_rule": (
            "Union capture groups sharing sequence_id; assign each component by "
            f"SHA256('seed{seed}\\0' + sorted component group IDs), thresholds "
            "<0.70 train, <0.85 validation, otherwise sealed_audit."
        ),
        "rows": len(rows),
        "groups": len(group_splits),
        "sequences": len(sequence_splits),
        "split_integrity": {"group_overlap": 0, "sequence_overlap": 0},
        "splits": split_summary,
        "assignment_receipt_sha256": hashlib.sha256(
            (json.dumps(assignment_receipt, sort_keys=True, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
        ).hexdigest(),
    }
    return receipt, assignment_receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--hf-card-revision", default=DEFAULT_HF_CARD_REVISION)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = args.output_dir / "split-receipt.json"
    assignments_path = args.output_dir / "split-assignments.json"
    if receipt_path.exists() or assignments_path.exists():
        raise SystemExit("output receipt exists; choose a new output directory")
    receipt, assignments = build_receipts(
        args.index,
        expected_sha256=args.expected_sha256,
        seed=args.seed,
        hf_card_revision=args.hf_card_revision,
    )
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    assignments_path.write_text(json.dumps(assignments, indent=2) + "\n", encoding="utf-8")
    output = {"receipt": str(receipt_path), "assignments": str(assignments_path), **receipt}
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
