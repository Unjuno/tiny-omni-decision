"""Compare frozen iNaturalist IDs with explicitly supplied media manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

IDENTITY_KEYS = ("observation_id", "photo_id", "sound_id")


def _rows(path: Path) -> Iterable[dict]:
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
            yield row


def _identity(row: dict, key: str) -> str | None:
    aliases = {
        "observation_id": ("observation_id", "inat_observation_id"),
        "photo_id": ("photo_id", "inat_photo_id"),
        "sound_id": ("sound_id", "inat_sound_id"),
    }
    value = next((row[name] for name in aliases[key] if row.get(name) is not None), None)
    return None if value is None else str(value)


def audit_overlap(candidate_dir: Path, inventory_roots: list[Path]) -> dict:
    candidate_ids = {key: set() for key in IDENTITY_KEYS}
    candidate_receipts = {}
    for split in ("train", "validation"):
        path = candidate_dir / f"{split}.jsonl"
        candidate_receipts[split] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for row in _rows(path):
            for key in IDENTITY_KEYS:
                value = _identity(row, key)
                if value is not None:
                    candidate_ids[key].add(value)

    inventory_patterns = {
        "media_manifest": ("*-media-manifest.jsonl",),
        "feature_rows": ("feature-rows.jsonl",),
        "media_receipts": ("media-receipts.jsonl",),
        "split_rows": ("train-rows.jsonl", "validation-rows.jsonl"),
        "prior_screen_rows": (
            "train.jsonl",
            "validation.jsonl",
            "candidate-manifest.jsonl",
        ),
    }
    inventory_files = sorted(
        {
            (path.resolve(), kind)
            for root in inventory_roots
            for kind, patterns in inventory_patterns.items()
            for pattern in patterns
            for path in root.glob(f"inat*/**/{pattern}")
            if path.parent.resolve() != candidate_dir.resolve()
            if kind != "media_manifest"
            or path.name.startswith(("train-", "validation-"))
        },
        key=lambda item: (str(item[0]), item[1]),
    )
    known_ids = {key: set() for key in IDENTITY_KEYS}
    receipts = []
    kind_ids = {kind: {key: set() for key in IDENTITY_KEYS} for kind in inventory_patterns}
    for path, kind in inventory_files:
        row_count = 0
        file_ids = {key: set() for key in IDENTITY_KEYS}
        for row in _rows(path):
            row_count += 1
            for key in IDENTITY_KEYS:
                value = _identity(row, key)
                if value is not None:
                    file_ids[key].add(value)
                    known_ids[key].add(value)
                    kind_ids[kind][key].add(value)
        receipts.append(
            {
                "path": str(path),
                "kind": kind,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rows": row_count,
                "identity_counts": {key: len(file_ids[key]) for key in IDENTITY_KEYS},
            }
        )

    return {
        "format": "inat_media_manifest_overlap_audit_v1",
        "candidate_manifests": candidate_receipts,
        "inventory_manifests": receipts,
        "known_identity_counts": {key: len(known_ids[key]) for key in IDENTITY_KEYS},
        "candidate_identity_counts": {
            key: len(candidate_ids[key]) for key in IDENTITY_KEYS
        },
        "overlap_counts": {
            key: len(candidate_ids[key] & known_ids[key]) for key in IDENTITY_KEYS
        },
        "overlap_counts_by_inventory_kind": {
            kind: {
                key: len(candidate_ids[key] & values[key])
                for key in IDENTITY_KEYS
            }
            for kind, values in kind_ids.items()
        },
        "scope_limit": (
            "Scanned named identity-bearing iNaturalist JSONL artifacts under the "
            "supplied roots; candidate directory was excluded. This is not a "
            "complete project-wide or global exposure audit."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--inventory-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_overlap(args.candidate_dir, args.inventory_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary_keys = ("known_identity_counts", "candidate_identity_counts", "overlap_counts")
    print(json.dumps({key: result[key] for key in summary_keys}, indent=2))


if __name__ == "__main__":
    main()
