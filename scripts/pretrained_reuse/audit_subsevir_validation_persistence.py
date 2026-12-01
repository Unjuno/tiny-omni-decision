"""Post-hoc, read-only transition-stratified audit of saved sub-SEVIR predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_SPLIT_SHA256 = "2efe68a530b9a1a1ef3b6bf6aef4edd913f0f36af9f1d34cf898ac414b9092a7"
EXPECTED_METADATA_SHA256 = "cdcef87021e848a08f661e7caa30abb7a31810d7326f7c9a286c468d0523101a"
EXPECTED_VALIDATION_IDS_SHA256 = "9518de4db2249014392ba51eab36133b18e338d72b77d823853005d53bf63ba4"
EXPECTED_PREDICTION_SHA256 = {
    "joint": "543fca252eda068f0355acec932441d673c3f90f746b7c856c2fac6a29de67e0",
    "radar": "bff4cb76ebcbb1755bb74d0e291e680dc4ed1c151e3c30f191d7de28c6ad1158",
}
TARGET_RE = re.compile(r"^(?P<event>[^:]+):target-(?P<index>[0-9]+)$")
TRANSITIONS = ("0->0", "0->1", "1->0", "1->1")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_predictions(
    previous: np.ndarray,
    target: np.ndarray,
    groups: list[str],
    predictions: dict[str, np.ndarray],
    *,
    seed: int = 17,
    replicates: int = 2_000,
) -> dict[str, Any]:
    previous = np.asarray(previous, dtype=np.int8)
    target = np.asarray(target, dtype=np.int8)
    group_array = np.asarray(groups, dtype=str)
    if previous.ndim != 1 or target.ndim != 1 or group_array.ndim != 1:
        raise ValueError("labels and groups must be one-dimensional")
    if len(previous) == 0 or not (len(previous) == len(target) == len(group_array)):
        raise ValueError("labels and groups must have the same nonzero length")
    if not np.isin(previous, [0, 1]).all() or not np.isin(target, [0, 1]).all():
        raise ValueError("labels must be binary")
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    for name, values in predictions.items():
        if np.asarray(values).shape != target.shape or not np.isin(values, [0, 1]).all():
            raise ValueError(f"{name} predictions must be binary and match the targets")

    categories = {
        f"{before}->{after}": (previous == before) & (target == after)
        for before, after in ((0, 0), (0, 1), (1, 0), (1, 1))
    }
    unique_groups = sorted(set(group_array.tolist()))
    metric_masks = {"overall": np.ones(len(target), dtype=bool), **categories}
    metric_masks["changed"] = categories["0->1"] | categories["1->0"]
    result: dict[str, Any] = {
        "samples": len(target),
        "source_groups": len(unique_groups),
        "previous_positive_rate": float(previous.mean()),
        "target_positive_rate": float(target.mean()),
        "persistence_rule_accuracy": float((previous == target).mean()),
        "transition_support": {
            name: {
                "samples": int(mask.sum()),
                "groups": len(set(group_array[mask].tolist())),
            }
            for name, mask in categories.items()
        },
        "models": {},
    }

    for name, values in predictions.items():
        correct = np.asarray(values) == target
        model_result = {
            "accuracy": float(correct.mean()),
            "accuracy_by_transition": {
                category: float(correct[mask].mean()) if mask.any() else None
                for category, mask in categories.items()
            },
            "accuracy_on_changed_targets": float(correct[metric_masks["changed"]].mean())
            if metric_masks["changed"].any()
            else None,
            "delta_vs_persistence_rule": float(correct.mean() - (previous == target).mean()),
            "paired_group_bootstrap_model_minus_persistence": {},
        }
        rng = np.random.default_rng(seed)
        per_group_indices = {group: np.flatnonzero(group_array == group) for group in unique_groups}
        for metric_name, mask in metric_masks.items():
            differences: list[float] = []
            for _ in range(replicates):
                sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
                indices = np.concatenate([per_group_indices[group] for group in sampled_groups])
                indices = indices[mask[indices]]
                if len(indices):
                    differences.append(
                        float(
                            correct[indices].mean() - (previous[indices] == target[indices]).mean()
                        )
                    )
            model_result["paired_group_bootstrap_model_minus_persistence"][metric_name] = {
                "mean_difference": float(
                    correct[mask].mean() - (previous[mask] == target[mask]).mean()
                )
                if mask.any()
                else None,
                "ci95": [float(value) for value in np.quantile(differences, [0.025, 0.975])]
                if differences
                else None,
                "valid_replicates": len(differences),
            }
        result["models"][name] = model_result
    result["bootstrap"] = {
        "unit": "frozen source group",
        "replicates": replicates,
        "seed": seed,
        "interval": "paired percentile 95%",
    }
    return result


def run_audit(
    zarr_path: Path,
    split_path: Path,
    prediction_paths: dict[str, Path],
    *,
    expected_prediction_hashes: dict[str, str] = EXPECTED_PREDICTION_SHA256,
    seed: int = 17,
    replicates: int = 2_000,
) -> dict[str, Any]:
    import zarr
    from numcodecs import blosc

    blosc.set_nthreads(1)
    split_hash = sha256_file(split_path)
    if split_hash != EXPECTED_SPLIT_SHA256:
        raise ValueError(f"frozen source-group split hash mismatch: {split_hash}")
    metadata_hash = sha256_file(zarr_path / ".zmetadata")
    if metadata_hash != EXPECTED_METADATA_SHA256:
        raise ValueError(f"Zarr metadata hash mismatch: {metadata_hash}")
    split = json.loads(split_path.read_bytes())
    validation = split["splits"]["validation"]
    train = split["splits"]["train"]
    if (
        set(train["group_ids"]) & set(validation["group_ids"])
        or set(train["event_ids"]) & set(validation["event_ids"])
        or set(train["sample_ids"]) & set(validation["sample_ids"])
    ):
        raise ValueError("frozen split has train/validation identity overlap")

    expected_ids = validation["sample_ids"]
    validation_ids_sha256 = hashlib.sha256(
        ("\n".join(expected_ids) + "\n").encode("utf-8")
    ).hexdigest()
    if validation_ids_sha256 != EXPECTED_VALIDATION_IDS_SHA256:
        raise ValueError("frozen validation sample-ID hash mismatch")
    event_to_group = split["event_group_ids"]
    prediction_rows: dict[str, dict[str, dict[str, Any]]] = {}
    for name, path in prediction_paths.items():
        actual_hash = sha256_file(path)
        if actual_hash != expected_prediction_hashes[name]:
            raise ValueError(f"{name} prediction hash mismatch: {actual_hash}")
        rows: dict[str, dict[str, Any]] = {}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                sample_id = row["sample_id"]
                if sample_id in rows:
                    raise ValueError(f"duplicate {name} prediction ID: {sample_id}")
                rows[sample_id] = row
        if set(rows) != set(expected_ids):
            raise ValueError(f"{name} predictions do not exactly match frozen validation IDs")
        prediction_rows[name] = rows

    records: list[tuple[str, int, str]] = []
    for sample_id in expected_ids:
        match = TARGET_RE.fullmatch(sample_id)
        if match is None:
            raise ValueError(f"unrecognized validation sample ID: {sample_id}")
        event, target_index = match.group("event"), int(match.group("index"))
        group = event_to_group.get(event)
        if group not in set(validation["group_ids"]) or target_index < 1:
            raise ValueError(
                f"sample outside frozen validation groups or lacks history: {sample_id}"
            )
        records.append((event, target_index, group))
    row_indices = sorted(
        {index for _, target_index, _ in records for index in (target_index - 1, target_index)}
    )
    root = zarr.open_group(str(zarr_path), mode="r")
    row_ids = root["id"]
    labels = root["label_1d_class"]
    observed_ids = np.asarray(row_ids.oindex[row_indices], dtype=str)
    label_values = np.asarray(labels.oindex[row_indices], dtype=np.int8)
    label_by_row = dict(zip(row_indices, label_values, strict=True))
    for event, target_index, _ in records:
        positions = np.searchsorted(row_indices, [target_index - 1, target_index])
        if not np.all(observed_ids[positions] == event):
            raise ValueError(
                f"adjacent label rows do not match event identity: {event}:{target_index}"
            )

    previous = np.asarray([label_by_row[target_index - 1] for _, target_index, _ in records])
    target = np.asarray([label_by_row[target_index] for _, target_index, _ in records])
    groups = [group for _, _, group in records]
    model_predictions: dict[str, np.ndarray] = {}
    target_by_id = {
        sample_id: int(label_by_row[target_index])
        for sample_id, (_, target_index, _) in zip(expected_ids, records, strict=True)
    }
    for name, rows in prediction_rows.items():
        predictions = []
        for sample_id in expected_ids:
            row = rows[sample_id]
            if row["target"] != target_by_id[sample_id]:
                raise ValueError(f"saved prediction target differs from source label: {sample_id}")
            if row["event_id"] != sample_id.split(":target-", maxsplit=1)[0]:
                raise ValueError(f"saved prediction event identity mismatch: {sample_id}")
            if row.get("options") != ["no_lightning", "lightning"]:
                raise ValueError(f"saved prediction option order mismatch: {sample_id}")
            predictions.append(int(row["prediction"]))
        model_predictions[name] = np.asarray(predictions, dtype=np.int8)

    summary = summarize_predictions(
        previous, target, groups, model_predictions, seed=seed, replicates=replicates
    )
    return {
        "schema_version": 1,
        "status": "posthoc_exposed_validation_transition_diagnostic_complete",
        "parent_commit_before_diagnostic": "baf9fcb35f7ca8f01a1c0b13f3b0d3b775a2bffa",
        "data": {
            "zarr_metadata_sha256": metadata_hash,
            "source_group_split_sha256": split_hash,
            "validation_sample_count": len(expected_ids),
            "validation_sample_ids_sha256_newline_delimited": validation_ids_sha256,
            "validation_source_groups": len(set(groups)),
            "label_rows_read": len(row_indices),
            "validation_is_exposed_and_was_used_for_checkpoint_selection": True,
        },
        "predictions": {
            name: {
                "path": str(path),
                "sha256": sha256_file(path),
                "selected_checkpoint_reloaded_before_inference_in_original_run": True,
            }
            for name, path in prediction_paths.items()
        },
        "method": {
            "validation_labels_read": True,
            "sealed_audit_labels_read": False,
            "feature_arrays_read": False,
            "checkpoint_loaded": False,
            "inference_or_training_performed": False,
            "gpu_used": False,
            "reason_for_posthoc_analysis": (
                "data/task validity diagnostic only; no model selection or tuning"
            ),
        },
        "result": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--joint-predictions", type=Path, required=True)
    parser.add_argument("--radar-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.output}")
    result = run_audit(
        args.zarr,
        args.split,
        {"joint": args.joint_predictions, "radar": args.radar_predictions},
        seed=args.seed,
        replicates=args.replicates,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "result": result["result"]}, indent=2))


if __name__ == "__main__":
    main()
