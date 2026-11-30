"""Audit uncertainty induced by shared FLEURS dev distractor transcripts.

Metadata and saved predictions only: no media, model weights, fitting,
checkpoint selection, official dev/test, or sealed audit are loaded.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.fleurs_patha_support import metric_summary
from tiny_omni_decision.dataset import sha256_file


def shared_distractor_components(
    examples: list[dict[str, Any]], conditions: list[str]
) -> list[list[int]]:
    """Return target-group components linked by any shared negative source."""
    by_group: dict[int, dict[str, Any]] = {}
    for row in examples:
        group_id = int(row["sentence_id"])
        prior = by_group.setdefault(group_id, row)
        for condition in conditions:
            if prior["distractors"][condition] != row["distractors"][condition]:
                raise ValueError("distractor set changes across recordings of one target group")
    adjacency = {group_id: set() for group_id in by_group}
    targets_by_source: dict[int, set[int]] = defaultdict(set)
    for group_id, row in by_group.items():
        for condition in conditions:
            for distractor in row["distractors"][condition]:
                targets_by_source[int(distractor["sentence_id"])].add(group_id)
    for targets in targets_by_source.values():
        for target in targets:
            adjacency[target].update(targets - {target})
    components: list[list[int]] = []
    seen: set[int] = set()
    for start in sorted(adjacency):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        component = []
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current] - seen:
                seen.add(neighbor)
                stack.append(neighbor)
        components.append(sorted(component))
    return sorted(components, key=lambda component: component[0])


def _load_group_predictions(
    path: Path,
    examples: list[dict[str, Any]],
    conditions: list[str],
    expected_arms: set[str],
) -> dict[str, dict[str, dict[int, dict[str, Any]]]]:
    expected = {
        (arm, condition, int(row["sentence_id"]), row["audio_file"]): row
        for arm in expected_arms
        for condition in conditions
        for row in examples
    }
    records: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            arm = item["arm"]
            if arm not in expected_arms:
                continue
            key = (arm, item["condition"], int(item["sentence_id"]), item["audio_file"])
            if key not in expected or key in seen:
                raise ValueError("prediction row is unexpected or duplicated")
            source = expected[key]
            if (
                item["target_index"] != source["target_index"]
                or item["options"] != source["options_by_condition"][item["condition"]]
            ):
                raise ValueError("saved prediction does not match frozen task row")
            seen.add(key)
            probabilities = np.asarray(item["probabilities"], dtype=np.float64)
            if (
                probabilities.shape != (4,)
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0)
                or not np.isclose(probabilities.sum(), 1.0, atol=1e-5)
            ):
                raise ValueError("invalid saved probability vector")
            records[(arm, item["condition"], int(item["sentence_id"]))].append(
                {"probabilities": probabilities, "target": int(item["target_index"])}
            )
    if seen != set(expected):
        raise ValueError(f"missing prediction rows: {len(set(expected) - seen)}")
    grouped: dict[str, dict[str, dict[int, dict[str, Any]]]] = {
        arm: {condition: {} for condition in conditions} for arm in expected_arms
    }
    for (arm, condition, group_id), rows in records.items():
        targets = {row["target"] for row in rows}
        if len(targets) != 1:
            raise ValueError("target option changes across recordings in a group")
        grouped[arm][condition][group_id] = {
            "probabilities": np.stack([row["probabilities"] for row in rows]).mean(axis=0),
            "target": targets.pop(),
            "recordings": len(rows),
        }
    return grouped


def _metrics_for_groups(rows: dict[int, dict[str, Any]], group_ids: list[int]):
    probabilities = np.stack([rows[group_id]["probabilities"] for group_id in group_ids])
    targets = np.asarray([rows[group_id]["target"] for group_id in group_ids], dtype=np.int64)
    return metric_summary(probabilities, targets)


def clustered_paired_bootstrap(
    grouped: dict[str, dict[str, dict[int, dict[str, Any]]]],
    components: list[list[int]],
    *,
    conditions: list[str],
    comparisons: dict[str, tuple[str, str]],
    replicates: int = 10_000,
    seed: int = 17,
) -> dict[str, Any]:
    """Resample connected target groups as clusters, preserving all predictions."""
    if len(components) < 2 or replicates < 1:
        raise ValueError("cluster bootstrap requires at least two components and one replicate")
    rng = random.Random(seed)
    output = {}
    for condition in conditions:
        output[condition] = {}
        for label, (left_arm, right_arm) in comparisons.items():
            left_rows = grouped[left_arm][condition]
            right_rows = grouped[right_arm][condition]
            if set(left_rows) != set(right_rows):
                raise ValueError("paired model arms do not share identical validation groups")
            if any(
                left_rows[group_id]["target"] != right_rows[group_id]["target"]
                for group_id in left_rows
            ):
                raise ValueError("paired model arms have mismatched targets")
            ordered_groups = sorted(left_rows)
            left_point = _metrics_for_groups(left_rows, ordered_groups)
            right_point = _metrics_for_groups(right_rows, ordered_groups)
            differences = defaultdict(list)
            for _ in range(replicates):
                chosen = [rng.randrange(len(components)) for _ in components]
                sample = [group_id for index in chosen for group_id in components[index]]
                left = _metrics_for_groups(left_rows, sample)
                right = _metrics_for_groups(right_rows, sample)
                for metric in ("accuracy", "nll", "brier", "ece_15"):
                    differences[metric].append(left[metric] - right[metric])
            output[condition][label] = {
                "observed_left_minus_right": {
                    metric: left_point[metric] - right_point[metric]
                    for metric in differences
                },
                "bootstrap_mean_left_minus_right": {
                    metric: float(np.mean(values)) for metric, values in differences.items()
                },
                "percentile_95_ci": {
                    metric: [
                        float(np.quantile(values, 0.025)),
                        float(np.quantile(values, 0.975)),
                    ]
                    for metric, values in differences.items()
                },
                "replicates": replicates,
                "seed": seed,
            }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reference-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--expected-predictions-sha256", required=True)
    parser.add_argument("--expected-reference-predictions-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    inputs = {}
    for name, path, expected in (
        ("manifest", args.manifest, args.expected_manifest_sha256),
        ("predictions", args.predictions, args.expected_predictions_sha256),
        (
            "reference_predictions",
            args.reference_predictions,
            args.expected_reference_predictions_sha256,
        ),
    ):
        actual = sha256_file(path.resolve(strict=True))
        if actual.lower() != expected.lower():
            raise ValueError(f"{name} SHA-256 mismatch: {actual}")
        inputs[name] = actual
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("source_constraints", {}).get("sealed_audit_opened") is not False:
        raise ValueError("unexpected sealed-audit state in frozen manifest")
    examples = manifest["examples"]["dev"]
    conditions = manifest["conditions"]
    components = shared_distractor_components(examples, conditions)
    current = _load_group_predictions(
        args.predictions, examples, conditions, {"joint", "text_only"}
    )
    reference = _load_group_predictions(
        args.reference_predictions,
        examples,
        conditions,
        {"old_patha_joint_reference"},
    )
    grouped = {**current, **reference}
    summaries = {
        arm: {
            condition: _metrics_for_groups(rows, sorted(rows))
            for condition, rows in grouped[arm].items()
        }
        for arm in grouped
    }
    bootstrap = clustered_paired_bootstrap(
        grouped,
        components,
        conditions=conditions,
        comparisons={
            "joint_minus_text_only": ("joint", "text_only"),
            "joint_minus_old_reference": ("joint", "old_patha_joint_reference"),
        },
    )
    result = {
        "status": "saved_prediction_dependency_audit_complete",
        "scope": "exposed development predictions only; no refit or selection",
        "input_sha256": inputs,
        "target_sentence_groups": len({int(row["sentence_id"]) for row in examples}),
        "distractor_source_groups_by_condition": {
            condition: len(
                {
                    int(item["sentence_id"])
                    for row in examples
                    for item in row["distractors"][condition]
                }
            )
            for condition in conditions
        },
        "shared_distractor_connected_components": {
            "count": len(components),
            "sizes": sorted((len(component) for component in components), reverse=True),
            "definition": (
                "target groups linked when sharing any distractor source group "
                "across either condition"
            ),
        },
        "group_level_metrics": summaries,
        "cluster_bootstrap": bootstrap,
        "bootstrap_warning": (
            "Few connected source components remain, so percentile intervals are coarse. "
            "Speaker IDs are unavailable; exposed groups also selected the new checkpoint."
        ),
        "sealed_audit_accessed": False,
        "official_fleurs_dev_or_test_accessed": False,
        "model_loaded_or_fitted": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
