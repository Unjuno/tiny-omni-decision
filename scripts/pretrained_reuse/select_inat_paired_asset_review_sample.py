"""Select a deterministic, train-only iNaturalist pair-quality review sample."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

IDENTITY_KEYS = ("observation_id", "photo_id", "sound_id")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_sample(
    candidate_dir: Path,
    audit_summary_path: Path,
    taxa_path: Path,
    *,
    seed: int = 17,
    per_class: int = 5,
) -> dict:
    if seed < 0 or per_class < 1:
        raise ValueError("seed must be nonnegative and per_class must be positive")
    audit = json.loads(audit_summary_path.read_text(encoding="utf-8"))
    known = {key: set() for key in IDENTITY_KEYS}
    inventory_receipts = []
    for receipt in audit["inventory_manifests"]:
        path = Path(receipt["path"])
        if _hash(path) != receipt["sha256"]:
            raise ValueError(f"inventory hash changed: {path}")
        inventory_receipts.append({"path": str(path), "sha256": receipt["sha256"]})
        for row in _read_jsonl(path):
            for key in IDENTITY_KEYS:
                value = row.get(key)
                if value is not None:
                    known[key].add(str(value))

    taxa_rows = _read_jsonl(taxa_path)
    taxa = {str(row["id"]): row for row in taxa_rows}
    class_by_taxon = {
        str(row["id"]): (str(row["name"]), str(row["id"]))
        for row in taxa_rows
        if row.get("rank") == "class"
    }
    resolved_class = {}
    for taxon_id, row in taxa.items():
        for ancestor_id in row.get("ancestor_ids", []):
            if str(ancestor_id) in class_by_taxon:
                resolved_class[taxon_id] = class_by_taxon[str(ancestor_id)]
                break

    train_path = candidate_dir / "train.jsonl"
    validation_path = candidate_dir / "validation.jsonl"
    train_rows = _read_jsonl(train_path)

    clean_by_class = defaultdict(list)
    for row in train_rows:
        if row.get("split") != "train":
            raise ValueError("candidate train file contains a non-train row")
        if any(
            row.get(key) is not None and str(row[key]) in known[key]
            for key in IDENTITY_KEYS
        ):
            continue
        taxon = resolved_class.get(str(row.get("taxon_id")))
        if taxon is None:
            raise ValueError(f"taxonomy class missing for taxon {row.get('taxon_id')}")
        class_name, class_id = taxon
        clean_by_class[class_name, class_id].append(row)

    chosen = []
    used_observers = set()
    for class_name, class_id in sorted(clean_by_class):
        rows = sorted(
            clean_by_class[class_name, class_id],
            key=lambda row: hashlib.sha256(
                f"inat-pair-review|{seed}|{row['observation_id']}".encode()
            ).hexdigest(),
        )
        added = 0
        for row in rows:
            observer = str(row["observer_group_sha256"])
            if observer in used_observers:
                continue
            chosen.append(
                {
                    "observation_id": str(row["observation_id"]),
                    "photo_id": str(row["photo_id"]),
                    "sound_id": str(row["sound_id"]),
                    "taxon_id": str(row["taxon_id"]),
                    "taxon_name": str(row["taxon_name"]),
                    "class_id": class_id,
                    "class_name": class_name,
                    "observer_group_sha256": observer,
                }
            )
            used_observers.add(observer)
            added += 1
            if added == per_class:
                break

    if not chosen:
        raise ValueError("no eligible clean training rows")
    sample_order = sorted(
        chosen,
        key=lambda row: hashlib.sha256(
            f"inat-pair-review-order|{seed}|{row['observation_id']}".encode()
        ).hexdigest(),
    )
    for index, row in enumerate(sample_order, 1):
        row["blind_id"] = f"pair-{index:03d}"

    media_ids = {
        key: [row[key] for row in sample_order]
        for key in ("observation_id", "photo_id", "sound_id")
    }
    if any(len(values) != len(set(values)) for values in media_ids.values()):
        raise ValueError("selected sample contains duplicate media identities")

    counts = defaultdict(int)
    for row in sample_order:
        counts[row["class_name"]] += 1
    return {
        "format": "inat_paired_asset_blind_review_selection_v1",
        "seed": seed,
        "policy": (
            "clean train rows only; exclude any historical observation/photo/sound ID; "
            "at most one sample per observer across classes; deterministic SHA-256 "
            "order; include every represented class with up to per_class rows"
        ),
        "per_class_cap": per_class,
        "candidate_train_sha256": _hash(train_path),
        "candidate_validation_sha256": _hash(validation_path),
        "historical_audit_summary_sha256": _hash(audit_summary_path),
        "taxonomy_cache_sha256": _hash(taxa_path),
        "historical_identity_manifest_files": inventory_receipts,
        "validation_rows_used_for_exclusion_or_selection": False,
        "selected_counts_by_class": dict(sorted(counts.items())),
        "selected_rows": sample_order,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--audit-summary", type=Path, required=True)
    parser.add_argument("--taxa", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = select_sample(
        args.candidate_dir,
        args.audit_summary,
        args.taxa,
        seed=args.seed,
        per_class=args.per_class,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["selected_counts_by_class"], indent=2))


if __name__ == "__main__":
    main()
