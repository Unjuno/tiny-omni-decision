"""Measure NLVR train-only presentation-position shortcuts without reading images."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_position_shortcut(train_jsonl: Path, audit_json: Path) -> dict[str, Any]:
    """Fit a position-only rule on frozen train groups and report held-out agreement."""
    audit = json.loads(audit_json.read_text(encoding="utf-8"))
    assignments = audit["splits"]["sample_assignment"]
    rows: list[tuple[str, str, int]] = []
    with train_jsonl.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record["identifier"])
            label = str(record["label"]).strip().casefold()
            if label not in {"true", "false"}:
                raise ValueError(f"unsupported label at line {line_number}: {label!r}")
            try:
                position = int(sample_id.rsplit("-", 1)[1])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"invalid presentation id at line {line_number}") from exc
            if position not in range(4):
                raise ValueError(f"presentation position outside 0..3: {sample_id}")
            if sample_id not in assignments:
                raise ValueError(f"sample missing from frozen split assignment: {sample_id}")
            rows.append((sample_id, label, position))

    ids = [sample_id for sample_id, _, _ in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate sample identifiers in source JSONL")
    extra_assignments = set(assignments) - set(ids)
    if extra_assignments:
        raise ValueError(f"split assignment has {len(extra_assignments)} unknown sample IDs")

    train_counts: dict[int, Counter[str]] = defaultdict(Counter)
    split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for sample_id, label, position in rows:
        split = assignments[sample_id]
        if split not in {"train", "development"}:
            raise ValueError(f"unexpected split {split!r} for {sample_id}")
        split_counts[split][label] += 1
        if split == "train":
            train_counts[position][label] += 1

    position_rule = {
        position: counts["true"] >= counts["false"] for position, counts in train_counts.items()
    }
    if set(position_rule) != set(range(4)):
        raise ValueError("training groups do not contain all four presentation positions")

    results: dict[str, Any] = {}
    for split in ("train", "development"):
        selected = [row for row in rows if assignments[row[0]] == split]
        if not selected:
            raise ValueError(f"empty {split} split")
        position_rule_correct = sum(
            (label == "true") == position_rule[position] for _, label, position in selected
        )
        fixed_ab_cd_correct = sum(
            (label == "true") == (position < 2) for _, label, position in selected
        )
        prior_label = split_counts["train"].most_common(1)[0][0]
        prior_correct = sum(label == prior_label for _, label, _ in selected)
        by_position: dict[str, dict[str, int]] = {}
        for position in range(4):
            counts = Counter(
                label for _, label, row_position in selected if row_position == position
            )
            by_position[str(position)] = {label: counts[label] for label in ("false", "true")}
        results[split] = {
            "rows": len(selected),
            "label_counts": {label: split_counts[split][label] for label in ("false", "true")},
            "label_prior_accuracy": prior_correct / len(selected),
            "train_fitted_position_rule_accuracy": position_rule_correct / len(selected),
            "fixed_ab_true_cd_false_accuracy": fixed_ab_cd_correct / len(selected),
            "accuracy_gain_over_train_majority": (
                position_rule_correct - prior_correct
            ) / len(selected),
            "position_label_counts": by_position,
        }

    return {
        "source_jsonl_sha256": _sha256(train_jsonl),
        "split_audit_sha256": _sha256(audit_json),
        "sample_assignment_sha256": audit["splits"]["sample_assignment_sha256"],
        "rows": len(rows),
        "position_rule_fit": {
            str(position): {
                "false": train_counts[position]["false"],
                "true": train_counts[position]["true"],
                "predict": "true" if position_rule[position] else "false",
            }
            for position in range(4)
        },
        "splits": results,
        "interpretation": (
            "Metadata-only shortcut diagnostic; not model quality or evidence of visual reasoning."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--audit-json", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_position_shortcut(args.train_jsonl, args.audit_json)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
