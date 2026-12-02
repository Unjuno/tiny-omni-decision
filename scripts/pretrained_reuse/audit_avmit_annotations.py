"""Audit only the pinned, non-sealed AVMIT training metadata artifact.

The former mixed-CSV audit included source labels for IDs that had been
reserved as a prior project's sealed split. That path is retired. This command
has no ratings-CSV input and reads exactly one known TRAIN-only artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

APPROVED_TRAIN_METADATA = Path(
    r"D:\CodexArtifacts\pretrained-reuse-r2\avmit-metadata-gate-20261110-attempt-01"
    r"\split-v1\train.jsonl"
)
APPROVED_TRAIN_BYTES = 7_442_774
APPROVED_TRAIN_SHA256 = "a22632b9dfbb4b42cc1bb9fc0860f2ef9081aee9434786f8415264b27b79fab8"
APPROVED_TRAIN_ROWS = 38_231
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_FEATURE_RE = re.compile(r"^yt-([A-Za-z0-9_-]{11})_\d+\.tfrecord$", re.IGNORECASE)


def audit_train_bytes(raw: bytes) -> dict[str, Any]:
    """Verify the immutable train pin before decoding, then summarize its rows.

    The expected digest and counts are intentionally not caller-configurable;
    tests may exercise this parser using the production pin or assert rejection.
    """
    if len(raw) != APPROVED_TRAIN_BYTES:
        raise ValueError(f"approved TRAIN artifact byte count mismatch: {len(raw)}")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != APPROVED_TRAIN_SHA256:
        raise ValueError("approved TRAIN artifact SHA-256 mismatch")
    if not raw.endswith(b"\n"):
        raise ValueError("approved TRAIN JSONL must end with a newline")

    rows: list[dict[str, str]] = []
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line:
            raise ValueError(f"blank TRAIN JSONL record at line {line_number}")
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"invalid TRAIN JSONL record at line {line_number}") from exc
        if not isinstance(record, dict) or set(record) != {
            "asset_id_sha256",
            "feature_record",
            "split",
            "target_label",
        }:
            raise ValueError(f"unexpected TRAIN schema at line {line_number}")
        if record["split"] != "train":
            raise ValueError(f"non-TRAIN record at line {line_number}")
        asset_hash = record["asset_id_sha256"]
        feature_record = record["feature_record"]
        label = record["target_label"]
        if not isinstance(asset_hash, str) or not _SHA256_RE.fullmatch(asset_hash):
            raise ValueError(f"invalid asset hash at line {line_number}")
        if not isinstance(feature_record, str) or not feature_record:
            raise ValueError(f"missing feature record at line {line_number}")
        feature_path = Path(feature_record)
        if feature_path.is_absolute() or ".." in feature_path.parts:
            raise ValueError(f"unsafe feature record path at line {line_number}")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"missing target label at line {line_number}")
        rows.append(record)

    if len(rows) != APPROVED_TRAIN_ROWS:
        raise ValueError(f"approved TRAIN row count mismatch: {len(rows)}")
    feature_records = [row["feature_record"] for row in rows]
    if len(feature_records) != len(set(feature_records)):
        raise ValueError("duplicate feature_record in approved TRAIN metadata")

    labels = Counter(row["target_label"] for row in rows)
    asset_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    source_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    unparsed_source_records = 0
    for row in rows:
        asset_groups[row["asset_id_sha256"]].append(row)
        basename = Path(row["feature_record"]).name
        match = _SOURCE_FEATURE_RE.fullmatch(basename)
        if match:
            source_groups[match.group(1).casefold()].append(row)
        else:
            unparsed_source_records += 1

    source_label_sets = {
        source: {row["target_label"] for row in source_rows}
        for source, source_rows in source_groups.items()
    }
    cross_label_source_groups = sum(len(label_set) > 1 for label_set in source_label_sets.values())
    asset_label_sets = {
        asset: {row["target_label"] for row in asset_rows}
        for asset, asset_rows in asset_groups.items()
    }

    return {
        "schema_version": 1,
        "dataset": "Audiovisual Moments in Time (AVMIT)",
        "scope": "pinned prior-project TRAIN metadata only",
        "source_artifact": {
            "path_role": (
                "D:/CodexArtifacts/pretrained-reuse-r2/avmit-metadata-gate-20261110-attempt-01/"
                "split-v1/train.jsonl"
            ),
            "bytes": len(raw),
            "sha256": digest,
            "rows": len(rows),
        },
        "data_quality": {
            "unique_feature_records": len(feature_records),
            "unique_asset_hashes": len(asset_groups),
            "asset_hash_groups_with_multiple_records": sum(
                len(asset_rows) > 1 for asset_rows in asset_groups.values()
            ),
            "asset_hash_groups_with_multiple_labels": sum(
                len(label_set) > 1 for label_set in asset_label_sets.values()
            ),
            "parsed_source_video_id_groups": len(source_groups),
            "records_with_parsed_source_video_id": len(rows) - unparsed_source_records,
            "records_without_parsed_source_video_id": unparsed_source_records,
            "source_video_groups_with_multiple_records": sum(
                len(source_rows) > 1 for source_rows in source_groups.values()
            ),
            "source_video_groups_with_multiple_target_labels": cross_label_source_groups,
            "target_label_counts": dict(sorted(labels.items())),
            "vote_counts_or_rater_agreement": "unavailable in this TRAIN metadata schema",
            "split_overlap": "not assessed; no other split file was opened",
            "underlying_source_identity": (
                "filename-derived YouTube ID proxy only; not publisher-certified"
            ),
        },
        "isolation": {
            "mixed_ratings_csv_opened": False,
            "prior_sealed_ids_or_labels_opened": False,
            "validation_or_test_artifacts_opened": False,
            "features_or_media_opened": False,
            "model_or_gpu_used": False,
        },
        "fit_admission_status": "NOT_ADMITTED",
    }


def audit_approved_train(path: Path = APPROVED_TRAIN_METADATA) -> dict[str, Any]:
    """Read only the fixed approved TRAIN path and verify its exact bytes."""
    if path != APPROVED_TRAIN_METADATA:
        raise ValueError("only the fixed non-sealed TRAIN metadata path is allowed")
    if not path.is_file() or path.stat().st_size != APPROVED_TRAIN_BYTES:
        raise ValueError("approved TRAIN artifact is missing or has the wrong size")
    # Hash and parse the same byte buffer to avoid a path replacement race.
    return audit_train_bytes(path.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")
    report = audit_approved_train()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "source_artifact": report["source_artifact"],
                "fit_admission_status": report["fit_admission_status"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
