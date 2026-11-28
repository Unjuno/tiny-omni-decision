"""Materialize VizWiz train/validation files with media-group isolation."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.audit_vizwiz_train_annotations import (
    _assign_source_groups,
    _ordered_ids_hash,
    audit_train_annotations,
    load_train_json,
    normalize_text,
)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def materialize_splits(
    rows: list[dict[str, Any]],
    *,
    source_train_json_sha256: str,
    identity_manifest: dict[str, Any],
    identity_manifest_sha256: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Write train/validation JSONL and holdout IDs only, without overwriting."""
    repository_root = Path(__file__).resolve().parents[1]
    resolved_output = output_dir.resolve()
    if resolved_output == repository_root or repository_root in resolved_output.parents:
        raise ValueError("split data must be materialized outside the repository")
    if output_dir.exists():
        raise FileExistsError("output directory already exists; choose a fresh attempt path")
    identity_hashes = identity_manifest.get("image_id_to_sha256")
    if (
        identity_manifest.get("schema_version") != 1
        or identity_manifest.get("annotation_train_json_sha256")
        != source_train_json_sha256
        or identity_manifest.get("identity_kind") != "exact JPEG file-byte SHA-256"
        or not _is_sha256(source_train_json_sha256)
        or not _is_sha256(identity_manifest_sha256)
        or not _is_sha256(identity_manifest.get("archive_sha256"))
        or not isinstance(identity_hashes, dict)
    ):
        raise ValueError("image identity manifest is invalid or belongs to another train source")

    receipt = audit_train_annotations(
        rows,
        source_train_json_sha256,
        image_identity_sha256=identity_hashes,
        image_identity_manifest_sha256=identity_manifest_sha256,
    )
    if (
        receipt["split_integrity"]["normalized_question_overlap"] != 0
        or receipt["split_integrity"]["image_reference_overlap"] != 0
        or receipt["split_integrity"]["media_identity_overlap"] != 0
    ):
        raise ValueError("split integrity gate failed")

    assignments, expected_counts, component_by_image = _assign_source_groups(
        rows, image_identity_sha256=identity_hashes
    )
    split_rows: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
    }
    holdout_ids: list[str] = []
    split_ids: dict[str, list[str]] = {
        "train": [],
        "validation": [],
        "source_holdout": [],
    }
    split_questions: dict[str, set[str]] = defaultdict(set)
    split_components: dict[str, set[str]] = defaultdict(set)
    split_media: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        image_id = row["image"]
        split = assignments[image_id]
        split_ids[split].append(image_id)
        split_questions[split].add(normalize_text(row["question"]))
        split_components[split].add(component_by_image[image_id])
        split_media[split].add(identity_hashes[image_id])
        if split == "source_holdout":
            holdout_ids.append(image_id)
        else:
            split_rows[split].append(row)

    if {split: len(ids) for split, ids in split_ids.items()} != expected_counts:
        raise ValueError("materialized row counts differ from the split audit")
    pairs = (("train", "validation"), ("train", "source_holdout"), ("validation", "source_holdout"))
    if any(
        split_questions[left] & split_questions[right]
        or split_media[left] & split_media[right]
        or split_components[left] & split_components[right]
        for left, right in pairs
    ):
        raise ValueError("question/media/source group overlap detected")

    files: dict[str, bytes] = {}
    for split in ("train", "validation"):
        files[f"{split}.jsonl"] = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
            for row in split_rows[split]
        ).encode("utf-8")
    files["source_holdout_ids.txt"] = "".join(f"{image_id}\n" for image_id in holdout_ids).encode(
        "utf-8"
    )

    split_records: dict[str, dict[str, Any]] = {}
    for split, ids in split_ids.items():
        split_records[split] = {
            "rows": len(ids),
            "ordered_image_ids_sha256": _ordered_ids_hash(ids),
            "unique_questions": len(split_questions[split]),
            "normalized_questions_sha256": _sha256(
                "\n".join(sorted(split_questions[split])).encode()
            ),
            "unique_media_assets": len(split_media[split]),
            "media_sha256_set_sha256": _sha256("\n".join(sorted(split_media[split])).encode()),
            "source_group_components": len(split_components[split]),
        }
    manifest = {
        "schema_version": 1,
        "source": "VizWiz-VQA publisher train annotations only",
        "source_train_json_sha256": source_train_json_sha256,
        "image_identity_manifest_sha256": identity_manifest_sha256,
        "seed": receipt["seed"],
        "split_policy": receipt["split_policy"],
        "split_integrity": receipt["split_integrity"],
        "source_holdout_labels_materialized": False,
        "source_holdout_eligible_as_blind_sealed_audit": False,
        "validation_or_test_annotations_loaded": False,
        "splits": split_records,
        "files": {
            name: {"bytes": len(payload), "sha256": _sha256(payload)}
            for name, payload in files.items()
        },
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f"{output_dir.name}.staging-", dir=output_dir.parent
    ) as temp:
        staged = Path(temp)
        for name, payload in files.items():
            with (staged / name).open("xb") as stream:
                stream.write(payload)
        staged.rename(output_dir)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--image-identity-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows, source_sha256 = load_train_json(args.train_json)
    identity_bytes = args.image_identity_manifest.read_bytes()
    identity_manifest = json.loads(identity_bytes)
    manifest = materialize_splits(
        rows,
        source_train_json_sha256=source_sha256,
        identity_manifest=identity_manifest,
        identity_manifest_sha256=_sha256(identity_bytes),
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
