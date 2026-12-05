"""Measure what remains after excluding identities in the frozen local audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

IDENTITY_KEYS = ("observation_id", "photo_id", "sound_id")


def _read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_remainder(candidate_dir: Path, audit_summary_path: Path, taxa_path: Path) -> dict:
    audit = json.loads(audit_summary_path.read_text(encoding="utf-8"))
    known = {key: set() for key in IDENTITY_KEYS}
    for receipt in audit["inventory_manifests"]:
        path = Path(receipt["path"])
        if _sha256(path) != receipt["sha256"]:
            raise ValueError(f"inventory hash changed: {path}")
        for row in _read_rows(path):
            for key in IDENTITY_KEYS:
                value = row.get(key)
                if value is not None:
                    known[key].add(str(value))

    taxa_rows = _read_rows(taxa_path)
    taxa = {str(row["id"]): row for row in taxa_rows}
    classes = {
        str(row["id"]): str(row["name"])
        for row in taxa_rows
        if row.get("rank") == "class"
    }
    class_by_taxon = {}
    for taxon_id, row in taxa.items():
        for ancestor_id in row.get("ancestor_ids", []):
            label = classes.get(str(ancestor_id))
            if label:
                class_by_taxon[taxon_id] = label
                break

    split_rows = {}
    split_groups = {}
    out = {}
    for split in ("train", "validation"):
        path = candidate_dir / f"{split}.jsonl"
        rows = _read_rows(path)
        if any(row.get("split") != split for row in rows):
            raise ValueError(f"rows in {path} do not all declare split={split}")
        groups = {str(row["observer_group_sha256"]) for row in rows}
        split_rows[split] = rows
        split_groups[split] = groups
        out[split] = {"manifest_sha256": _sha256(path), "rows": len(rows)}
        out[split]["unique_observer_groups_before_exclusion"] = len(groups)

    if split_groups["train"] & split_groups["validation"]:
        raise ValueError("candidate observer groups cross splits")
    for key in IDENTITY_KEYS:
        train_ids = {str(row[key]) for row in split_rows["train"] if row.get(key) is not None}
        val_ids = {str(row[key]) for row in split_rows["validation"] if row.get(key) is not None}
        if train_ids & val_ids:
            raise ValueError(f"candidate {key} crosses splits")

    for split in ("train", "validation"):
        rows = split_rows[split]
        remaining = [
            row
            for row in rows
            if not any(
                row.get(key) is not None and str(row[key]) in known[key]
                for key in IDENTITY_KEYS
            )
        ]
        class_counts = defaultdict(lambda: {"rows": 0, "observer_groups": set()})
        for row in remaining:
            label = class_by_taxon.get(str(row.get("taxon_id")), "UNKNOWN")
            class_counts[label]["rows"] += 1
            class_counts[label]["observer_groups"].add(str(row["observer_group_sha256"]))
        out[split].update(
            {
                "excluded_any_known_identity_rows": len(rows) - len(remaining),
                "remaining_rows": len(remaining),
                "remaining_unique_observer_groups": len(
                    {str(row["observer_group_sha256"]) for row in remaining}
                ),
                "remaining_by_class": {
                    label: {
                        "rows": values["rows"],
                        "observer_groups": len(values["observer_groups"]),
                    }
                    for label, values in sorted(class_counts.items())
                },
            }
        )

    return {
        "format": "inat_candidate_exposure_remainder_v1",
        "candidate_dir": str(candidate_dir),
        "candidate_split_manifests": out,
        "candidate_cross_split_observer_groups": 0,
        "historical_audit_summary_path": str(audit_summary_path),
        "historical_audit_summary_sha256": _sha256(audit_summary_path),
        "historical_inventory_file_count": len(audit["inventory_manifests"]),
        "historical_identity_union_counts": audit["known_identity_counts"],
        "taxonomy_cache_path": str(taxa_path),
        "taxonomy_cache_sha256": _sha256(taxa_path),
        "interpretation": (
            "Metadata-only count after removing candidate rows with any ID in "
            "the supplied local inventory. Not a corpus admission decision, "
            "model evaluation, or global non-exposure proof."
        ),
        "media_opened": False,
        "model_or_gpu_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--audit-summary", type=Path, required=True)
    parser.add_argument("--taxa", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_remainder(args.candidate_dir, args.audit_summary, args.taxa)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "train": result["candidate_split_manifests"]["train"],
                "validation": result["candidate_split_manifests"]["validation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
