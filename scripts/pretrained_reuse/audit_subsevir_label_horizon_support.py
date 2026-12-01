"""Train-only audit of sub-SEVIR lightning-label change across forecast horizons."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_SPLIT_SHA256 = "2efe68a530b9a1a1ef3b6bf6aef4edd913f0f36af9f1d34cf898ac414b9092a7"
EXPECTED_ZMETADATA_SHA256 = "cdcef87021e848a08f661e7caa30abb7a31810d7326f7c9a286c468d0523101a"
EXPECTED_SOURCE_MANIFEST_SHA256 = "3adcaf1713a562772ff44ba0bbf15533c411eb187699b96d0764139745e46b4b"
EXPECTED_TRAIN_IDS_SHA256 = "128ac54eece12711bdaaf71a7cb1ba148d93a2d8f09dad7f4d990a72cd8edc0b"
TARGET_RE = re.compile(r"^(?P<event>[^:]+):target-(?P<index>[0-9]+)$")
HORIZONS = (1, 3, 6, 12)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_horizon(
    previous: np.ndarray,
    future: np.ndarray,
    groups: list[str],
    events: list[str],
    *,
    horizon_frames: int,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    previous = np.asarray(previous, dtype=np.int8)
    future = np.asarray(future, dtype=np.int8)
    group_array = np.asarray(groups, dtype=str)
    event_array = np.asarray(events, dtype=str)
    if any(array.ndim != 1 for array in (previous, future, group_array, event_array)):
        raise ValueError("labels, groups and events must be one-dimensional")
    if len(previous) == 0 or not (
        len(previous) == len(future) == len(group_array) == len(event_array)
    ):
        raise ValueError("labels, groups and events must have the same nonzero length")
    if not np.isin(previous, [0, 1]).all() or not np.isin(future, [0, 1]).all():
        raise ValueError("lightning labels must be binary 0/1")
    if horizon_frames < 1 or replicates <= 0:
        raise ValueError("horizon and bootstrap replicate count must be positive")

    group_values = sorted(set(group_array.tolist()))
    per_group: dict[str, dict[str, float | int]] = {}
    group_change, group_accuracy = [], []
    for group in group_values:
        mask = group_array == group
        changed = previous[mask] != future[mask]
        group_change.append(float(changed.mean()))
        group_accuracy.append(float((~changed).mean()))
        per_group[group] = {
            "samples": int(mask.sum()),
            "changed": int(changed.sum()),
            "change_rate": float(changed.mean()),
            "persistence_accuracy": float((~changed).mean()),
        }

    transitions = {
        f"{before}->{after}": (previous == before) & (future == after)
        for before, after in ((0, 0), (0, 1), (1, 0), (1, 1))
    }
    rng = np.random.default_rng(seed)
    change_rates = np.asarray(group_change, dtype=np.float64)
    persistence_rates = np.asarray(group_accuracy, dtype=np.float64)
    boot_change = np.empty(replicates, dtype=np.float64)
    boot_accuracy = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        selected = rng.integers(0, len(group_values), size=len(group_values))
        boot_change[index] = change_rates[selected].mean()
        boot_accuracy[index] = persistence_rates[selected].mean()

    return {
        "forecast_horizon_frames_from_last_observation": horizon_frames,
        "nominal_minutes": 5 * horizon_frames,
        "samples": len(previous),
        "unique_source_groups": len(group_values),
        "unique_events": len(set(event_array.tolist())),
        "previous_positive_rate": float(previous.mean()),
        "future_positive_rate": float(future.mean()),
        "transition_counts": {name: int(mask.sum()) for name, mask in transitions.items()},
        "groups_with_transition": {
            name: len(set(group_array[mask].tolist())) for name, mask in transitions.items()
        },
        "events_with_transition": {
            name: len(set(event_array[mask].tolist())) for name, mask in transitions.items()
        },
        "persistence_rule_accuracy": float((previous == future).mean()),
        "changed_rate": {
            "sample_weighted": float((previous != future).mean()),
            "macro_group": float(change_rates.mean()),
            "group_bootstrap_95_ci": [
                float(value) for value in np.quantile(boot_change, [0.025, 0.975])
            ],
        },
        "persistence_accuracy_macro_group": {
            "estimate": float(persistence_rates.mean()),
            "group_bootstrap_95_ci": [
                float(value) for value in np.quantile(boot_accuracy, [0.025, 0.975])
            ],
        },
        "bootstrap": {
            "unit": "source group",
            "replicates": replicates,
            "seed": seed,
            "interval": "percentile 95% for macro-group rates",
        },
        "per_group": per_group,
    }


def select_same_event_pairs(
    records: list[tuple[str, int, str]], id_lookup: dict[int, str], horizon_frames: int
) -> list[tuple[str, int, str]]:
    """Keep only train anchors whose previous and future row IDs match its train event."""
    if horizon_frames < 1:
        raise ValueError("horizon must be positive")
    return [
        (event, target_index, group)
        for event, target_index, group in records
        if id_lookup.get(target_index - 1) == event
        and id_lookup.get(target_index + horizon_frames - 1) == event
    ]


def run_audit(
    zarr_path: Path,
    split_path: Path,
    source_manifest_path: Path,
    *,
    seed: int = 17,
    replicates: int = 5_000,
) -> dict[str, Any]:
    import zarr
    from numcodecs import blosc

    blosc.set_nthreads(1)
    split_hash = sha256_file(split_path)
    if split_hash != EXPECTED_SPLIT_SHA256:
        raise ValueError(f"source-group split hash mismatch: {split_hash}")
    source_hash = sha256_file(source_manifest_path)
    if source_hash != EXPECTED_SOURCE_MANIFEST_SHA256:
        raise ValueError(f"source-task manifest hash mismatch: {source_hash}")
    metadata_hash = sha256_file(zarr_path / ".zmetadata")
    if metadata_hash != EXPECTED_ZMETADATA_SHA256:
        raise ValueError(f"Zarr metadata hash mismatch: {metadata_hash}")

    split = json.loads(split_path.read_bytes())
    if split.get("source_manifest_sha256") != source_hash:
        raise ValueError("frozen split does not reference the supplied task manifest")
    if split.get("labels_or_predictions_read") is not False:
        raise ValueError("frozen split receipt is not certified label-blind")
    train = split["splits"]["train"]
    validation = split["splits"]["validation"]
    train_groups = set(train["group_ids"])
    if (
        train_groups & set(validation["group_ids"])
        or set(train["event_ids"]) & set(validation["event_ids"])
        or set(train["sample_ids"]) & set(validation["sample_ids"])
    ):
        raise ValueError("frozen train/validation identities overlap")
    train_ids_hash = hashlib.sha256(("\n".join(train["sample_ids"]) + "\n").encode()).hexdigest()
    if train_ids_hash != EXPECTED_TRAIN_IDS_SHA256:
        raise ValueError(f"frozen train sample-ID hash mismatch: {train_ids_hash}")
    if len(train["sample_ids"]) != 9_032 or len(train_groups) != 1_675:
        raise ValueError("unexpected frozen source-group train cohort size")

    event_to_group = split["event_group_ids"]
    records: list[tuple[str, int, str]] = []
    for sample_id in train["sample_ids"]:
        match = TARGET_RE.fullmatch(sample_id)
        if match is None:
            raise ValueError(f"unrecognized train sample ID: {sample_id}")
        event, target_index = match.group("event"), int(match.group("index"))
        group = event_to_group.get(event)
        if group not in train_groups or target_index < 1:
            raise ValueError(f"sample outside frozen train group or lacks history: {sample_id}")
        records.append((event, target_index, group))
    if len({(event, index) for event, index, _ in records}) != len(records):
        raise ValueError("duplicate train event/target row")

    root = zarr.open_group(str(zarr_path), mode="r")
    if not {"id", "label_1d_class"}.issubset(set(root.array_keys())):
        raise ValueError("required ID or lightning-label array is missing")
    row_ids, labels = root["id"], root["label_1d_class"]
    if labels.shape != (60_000,):
        raise ValueError("unexpected lightning-label array shape")
    requested_rows = {
        index
        for _, target_index, _ in records
        for horizon in HORIZONS
        for index in (target_index - 1, target_index + horizon - 1)
        if 0 <= index < labels.shape[0]
    }
    row_indices = sorted(requested_rows)
    observed_ids = np.asarray(row_ids.oindex[row_indices], dtype=str)
    id_lookup = dict(zip(row_indices, observed_ids, strict=True))

    usable_by_horizon = {
        horizon: select_same_event_pairs(records, id_lookup, horizon) for horizon in HORIZONS
    }
    label_rows = sorted(
        {
            index
            for horizon, usable in usable_by_horizon.items()
            for _, target_index, _ in usable
            for index in (target_index - 1, target_index + horizon - 1)
        }
    )
    if label_rows:
        selected_labels = np.asarray(labels.oindex[label_rows], dtype=np.int8)
        label_lookup = dict(zip(label_rows, selected_labels, strict=True))
    else:
        label_lookup = {}

    horizons: dict[str, Any] = {}
    for horizon in HORIZONS:
        usable = usable_by_horizon[horizon]
        if not usable:
            horizons[str(horizon)] = {
                "status": "not_estimable_no_same_event_future_rows",
                "forecast_horizon_frames_from_last_observation": horizon,
                "nominal_minutes": 5 * horizon,
                "samples": 0,
                "reason": "no candidate future row had the anchor's frozen train event ID",
            }
            continue
        previous = np.asarray([label_lookup[index - 1] for _, index, _ in usable], dtype=np.int8)
        future = np.asarray(
            [label_lookup[index + horizon - 1] for _, index, _ in usable], dtype=np.int8
        )
        groups = [group for _, _, group in usable]
        events = [event for event, _, _ in usable]
        horizons[str(horizon)] = {
            "status": "estimable_train_only",
            **summarize_horizon(
                previous,
                future,
                groups,
                events,
                horizon_frames=horizon,
                seed=seed,
                replicates=replicates,
            ),
        }

    return {
        "schema_version": 1,
        "status": "complete_train_only_label_horizon_support_diagnostic",
        "parent_commit": "a5234edefebb51b42665a0a18a93d08f5bf88406",
        "source": {
            "zarr_metadata_sha256": metadata_hash,
            "source_group_split_sha256": split_hash,
            "source_task_manifest_sha256": source_hash,
            "train_sample_ids_sha256_newline_terminated": train_ids_hash,
            "train_samples": len(records),
            "train_source_groups": len(train_groups),
            "candidate_id_metadata_rows_read": len(row_indices),
        },
        "method": {
            "baseline": "predict future label as the last observed train label at target_index-1",
            "horizons": (
                "5, 15, 30, 60 minutes after the last observed label (5-minute frame cadence)"
            ),
            "arrays_read": ["id", "label_1d_class"],
            "label_rows_read_only_after_same_event_and_train_group_id_check": len(label_rows),
            "features_read": False,
            "validation_labels_read": False,
            "sealed_audit_labels_read": False,
            "predictions_or_models_read": False,
            "gpu_used": False,
            "resampling_unit": "frozen source group",
        },
        "result": horizons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--replicates", type=int, default=5_000)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.output}")
    result = run_audit(
        args.zarr,
        args.split,
        args.source_manifest,
        seed=args.seed,
        replicates=args.replicates,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: {k: v for k, v in value.items() if k != "per_group"}
                for key, value in result["result"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
