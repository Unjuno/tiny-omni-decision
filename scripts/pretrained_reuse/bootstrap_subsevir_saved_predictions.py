"""Recompute paired uncertainty from saved frozen-readout predictions by source group."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.evaluate_subsevir_dinov2_readouts import (
    VIEWS,
    _cluster_bootstrap,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_saved_predictions(
    *,
    predictions_path: Path,
    validation_features_dir: Path,
    source_groups_dir: Path,
    output_path: Path,
    seed: int = 17,
    repetitions: int = 2000,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite bootstrap report: {output_path}")
    group_report_path = source_groups_dir / "group-report.json"
    group_report = json.loads(group_report_path.read_text(encoding="utf-8"))
    if group_report.get("status") != "PASS_VALIDATION_SOURCE_GROUPS_DERIVED":
        raise ValueError("Source-group receipt did not pass")
    with np.load(predictions_path, allow_pickle=False) as saved:
        ids = saved["sample_ids"].astype(str)
        labels = saved["targets"].astype(np.int8)
        predictions = {view: saved[f"probabilities_{view}"] for view in VIEWS}
    feature_ids = np.load(validation_features_dir / "event_ids.npy", mmap_mode="r").astype(str)
    feature_labels = np.load(validation_features_dir / "labels.npy", mmap_mode="r").astype(np.int8)
    group_ids = np.load(source_groups_dir / "source_group_ids.npy", mmap_mode="r").astype(str)
    ordered_ids = np.load(source_groups_dir / "ordered_event_ids.npy", mmap_mode="r").astype(str)
    if not (ids.tolist() == feature_ids.tolist() == ordered_ids.tolist()):
        raise ValueError("Prediction, feature and metadata event row orders differ")
    if not np.array_equal(labels, feature_labels) or len(group_ids) != len(labels):
        raise ValueError("Prediction labels and source-group IDs do not align to features")
    if len(np.unique(group_ids)) != group_report["unique_candidate_source_groups"]:
        raise ValueError("Source-group IDs differ from the group receipt")

    result = {
        "status": "PASS_SAVED_PREDICTIONS_SOURCE_GROUP_BOOTSTRAP",
        "task": (
            "frame-level binary lightning-label classification; exact label-to-frame "
            "timing not independently verified"
        ),
        "predictions_sha256": sha256_file(predictions_path),
        "validation_features_manifest_sha256": sha256_file(
            validation_features_dir / "run-metadata.json"
        ),
        "source_group_report_sha256": sha256_file(group_report_path),
        "source_group_ids_sha256": group_report["ordered_source_group_ids_sha256"],
        "bootstrap": _cluster_bootstrap(
            labels,
            group_ids,
            predictions,
            seed=seed,
            repetitions=repetitions,
            cluster_unit="NOAA episode / connected near-time-spatial event group",
        ),
        "selection_or_model_fit_repeated": False,
        "sealed_audit_used": False,
        "limitation": (
            "Source groups use the frozen metadata rule and may not capture all physical-storm "
            "dependence; publisher validation is development data, not a blind test."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--source-groups", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repetitions", type=int, default=2000)
    args = parser.parse_args()
    print(
        json.dumps(
            bootstrap_saved_predictions(
                predictions_path=args.predictions,
                validation_features_dir=args.validation_features,
                source_groups_dir=args.source_groups,
                output_path=args.output,
                seed=args.seed,
                repetitions=args.repetitions,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
