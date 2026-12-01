"""Train-only transition audit for frozen sub-SEVIR lightning labels.

Reads the frozen source-group train IDs, matching row IDs, and only the two
adjacent train labels needed for each selected target. It never opens feature
arrays, validation/sealed-audit labels, predictions, or model checkpoints.
"""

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
TARGET_RE = re.compile(r"^(?P<event>[^:]+):target-(?P<index>[0-9]+)$")
TRANSITIONS = ((0, 0), (0, 1), (1, 0), (1, 1))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_transitions(
    previous: np.ndarray,
    target: np.ndarray,
    groups: list[str],
    events: list[str],
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    previous = np.asarray(previous, dtype=np.int8)
    target = np.asarray(target, dtype=np.int8)
    groups_array = np.asarray(groups, dtype=str)
    events_array = np.asarray(events, dtype=str)
    if any(array.ndim != 1 for array in (previous, target, groups_array, events_array)):
        raise ValueError("labels, groups and events must be one-dimensional")
    if len(previous) == 0 or not (
        len(previous) == len(target) == len(groups_array) == len(events_array)
    ):
        raise ValueError("labels, groups and events must have the same nonzero length")
    if not np.isin(previous, [0, 1]).all() or not np.isin(target, [0, 1]).all():
        raise ValueError("lightning labels must be binary 0/1")
    if replicates <= 0:
        raise ValueError("replicates must be positive")

    group_values = sorted(set(groups_array.tolist()))
    per_group: dict[str, dict[str, float | int]] = {}
    group_rates = {name: [] for name in ("onset", "cessation", "changed", "persistent")}
    for group in group_values:
        mask = groups_array == group
        before, after = previous[mask], target[mask]
        transitions = {
            "onset": (before == 0) & (after == 1),
            "cessation": (before == 1) & (after == 0),
            "changed": before != after,
            "persistent": before == after,
        }
        values: dict[str, float | int] = {"windows": int(mask.sum())}
        for name, condition in transitions.items():
            count = int(condition.sum())
            rate = count / int(mask.sum())
            values[f"{name}_count"] = count
            values[f"{name}_rate"] = rate
            group_rates[name].append(rate)
        per_group[group] = values

    rng = np.random.default_rng(seed)
    group_count = len(group_values)
    intervals: dict[str, dict[str, float]] = {}
    for name, values in group_rates.items():
        group_array = np.asarray(values, dtype=np.float64)
        draws = np.empty(replicates, dtype=np.float64)
        for index in range(replicates):
            draws[index] = group_array[rng.integers(0, group_count, size=group_count)].mean()
        low, high = np.quantile(draws, [0.025, 0.975])
        intervals[name] = {
            "macro_group_rate": float(group_array.mean()),
            "ci95_low": float(low),
            "ci95_high": float(high),
        }

    count_by_transition: dict[str, int] = {}
    events_by_transition: dict[str, int] = {}
    groups_by_transition: dict[str, int] = {}
    for before, after in TRANSITIONS:
        name = f"{before}->{after}"
        mask = (previous == before) & (target == after)
        count_by_transition[name] = int(mask.sum())
        groups_by_transition[name] = len(set(groups_array[mask].tolist()))
        events_by_transition[name] = len(set(events_array[mask].tolist()))

    return {
        "samples": len(previous),
        "unique_groups": group_count,
        "previous_positive_rate": float(previous.mean()),
        "target_positive_rate": float(target.mean()),
        "transition_counts_previous_to_target": count_by_transition,
        "groups_with_transition": groups_by_transition,
        "events_with_transition": events_by_transition,
        "persistence_rule_accuracy": float((previous == target).mean()),
        "rates": {
            name: {
                "sample_weighted_rate": float(
                    np.mean(
                        {
                            "onset": (previous == 0) & (target == 1),
                            "cessation": (previous == 1) & (target == 0),
                            "changed": previous != target,
                            "persistent": previous == target,
                        }[name]
                    )
                ),
                **intervals[name],
            }
            for name in group_rates
        },
        "per_group": per_group,
        "bootstrap": {
            "replicates": replicates,
            "seed": seed,
            "unit": "source group",
            "interval": "percentile 95% for macro-group rates",
        },
    }


def run_audit(
    zarr_path: Path,
    split_path: Path,
    source_manifest_path: Path,
    *,
    seed: int = 17,
    replicates: int = 5000,
) -> dict[str, Any]:
    import zarr
    from numcodecs import blosc

    blosc.set_nthreads(1)
    split_hash = sha256_file(split_path)
    if split_hash != EXPECTED_SPLIT_SHA256:
        raise ValueError(f"source-group split hash mismatch: {split_hash}")
    source_manifest_hash = sha256_file(source_manifest_path)
    if source_manifest_hash != EXPECTED_SOURCE_MANIFEST_SHA256:
        raise ValueError(f"source task manifest hash mismatch: {source_manifest_hash}")
    metadata_hash = sha256_file(zarr_path / ".zmetadata")
    if metadata_hash != EXPECTED_ZMETADATA_SHA256:
        raise ValueError(f"Zarr metadata hash mismatch: {metadata_hash}")

    split = json.loads(split_path.read_bytes())
    if split.get("source_manifest_sha256") != source_manifest_hash:
        raise ValueError("frozen split does not point to the supplied source task manifest")
    if split.get("labels_or_predictions_read") is not False:
        raise ValueError("frozen split receipt does not certify label-blind construction")
    train = split["splits"]["train"]
    validation = split["splits"]["validation"]
    if set(train["group_ids"]) & set(validation["group_ids"]):
        raise ValueError("train/validation group overlap")
    if set(train["event_ids"]) & set(validation["event_ids"]):
        raise ValueError("train/validation event overlap")
    if set(train["sample_ids"]) & set(validation["sample_ids"]):
        raise ValueError("train/validation sample overlap")

    train_groups = set(train["group_ids"])
    event_to_group = split["event_group_ids"]
    records: list[tuple[str, int, str]] = []
    for sample_id in train["sample_ids"]:
        match = TARGET_RE.fullmatch(sample_id)
        if match is None:
            raise ValueError(f"unrecognized train sample ID: {sample_id}")
        event, target_index = match.group("event"), int(match.group("index"))
        group = event_to_group.get(event)
        if group not in train_groups or target_index < 1:
            raise ValueError(f"sample is outside frozen train group or lacks history: {sample_id}")
        records.append((event, target_index, group))
    if len(records) != 9032 or len({index for _, index, _ in records}) != 9032:
        raise ValueError("unexpected frozen train target count or duplicate target rows")

    root = zarr.open_group(str(zarr_path), mode="r")
    if not {"id", "label_1d_class"}.issubset(set(root.array_keys())):
        raise ValueError("required ID or lightning-label array is missing")
    row_ids, labels = root["id"], root["label_1d_class"]
    if labels.shape != (60000,):
        raise ValueError("unexpected lightning-label array shape")
    row_indices = sorted(
        {index for _, target_index, _ in records for index in (target_index - 1, target_index)}
    )
    observed = np.asarray(row_ids.oindex[row_indices], dtype=str)
    if observed.shape != (len(row_indices),):
        raise ValueError("row identity lookup returned unexpected shape")
    for event, target_index, _ in records:
        positions = np.searchsorted(row_indices, [target_index - 1, target_index])
        if not np.all(observed[positions] == event):
            raise ValueError(f"label rows do not belong to sample event {event}:{target_index}")
    selected_labels = np.asarray(labels.oindex[row_indices], dtype=np.int8)
    label_lookup = {
        index: int(value) for index, value in zip(row_indices, selected_labels, strict=True)
    }
    previous = np.asarray(
        [label_lookup[target_index - 1] for _, target_index, _ in records], dtype=np.int8
    )
    target = np.asarray(
        [label_lookup[target_index] for _, target_index, _ in records], dtype=np.int8
    )
    groups = [group for _, _, group in records]
    events = [event for event, _, _ in records]
    summary = summarize_transitions(
        previous, target, groups, events, seed=seed, replicates=replicates
    )

    return {
        "schema_version": 1,
        "status": "complete_train_only_label_transition_diagnostic",
        "source_commit": "2e12c67190563e1c1c1f2e3d4c8c630f2de54067",
        "source": {
            "zarr_metadata_sha256": metadata_hash,
            "source_group_split_sha256": split_hash,
            "source_task_manifest_sha256": source_manifest_hash,
            "train_sample_count": len(records),
            "train_sample_ids_sha256_newline_delimited": hashlib.sha256(
                "\n".join(train["sample_ids"]).encode("utf-8")
            ).hexdigest(),
            "unique_target_rows": len({index for _, index, _ in records}),
            "unique_events": len({event for event, _, _ in records}),
            "source_groups": len(train_groups),
            "sample_ids_sorted": train["sample_ids"] == sorted(train["sample_ids"]),
        },
        "method": {
            "transition": (
                "label_1d_class[t-1] -> label_1d_class[t] for each frozen train target row t"
            ),
            "label_array": (
                "label_1d_class; read only at the 9,032 train target rows and their "
                "same-event predecessors"
            ),
            "validation_labels_read": False,
            "sealed_audit_labels_read": False,
            "feature_arrays_read": False,
            "predictions_or_models_read": False,
            "gpu_used": False,
        },
        "result": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--replicates", type=int, default=5000)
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
                "output": str(args.output),
                "samples": result["result"]["samples"],
                "groups": result["result"]["unique_groups"],
            }
        )
    )


if __name__ == "__main__":
    main()
