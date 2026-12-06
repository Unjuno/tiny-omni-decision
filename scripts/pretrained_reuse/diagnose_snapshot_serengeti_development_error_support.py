"""Relate saved Snapshot development predictions to consensus support metadata."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

COHORT_SHA256 = "b82c49ba9027fefa6118f3c63c35793ada36bb84745067bc0d5f1ab2dd806e3f"
CONSENSUS_SHA256 = "1cffda9c0dbc71596b1d258f569d1c0fc7f46e2bde2e95e9e0378d379b4c5180"
RUN_CONFIG_SHA256 = "5a6031f1cfd187a4e289ac9403eec8d61fde5f6c44ee1c87c65da5d94140ea40"
PREDICTION_SHA256 = {
    "presence/presence-development-predictions.json": (
        "5cdcd8ecfeb7c617592f502a1c262d48163a7183f8616c49e1f59a3b147625d9"
    ),
    "count/count-development-predictions.json": (
        "736ebe91e0d1591da8e163fe1ba4fab162aef9ae2a92f971e79e160c2105acef"
    ),
    "joint/presence-development-predictions.json": (
        "a04a1fd67b893fba06d72c3d5a35ace5db55b2bdf142ba1575c37d9dce5cd1ea"
    ),
    "joint/count-development-predictions.json": (
        "f3cc092197748fd34655b8e82c1bc94679955302d7f2c219d44dddaf0042a67e"
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bucket_votes(value: int) -> str:
    if value < 10:
        return "<10"
    if value < 15:
        return "10-14"
    return "15+"


def _bucket_images(value: int) -> str:
    if value <= 2:
        return "1-2"
    if value == 3:
        return "3"
    return "4+"


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "accuracy": None,
            "nll": None,
            "brier": None,
            "ece_15_bins": None,
        }
    correct: list[float] = []
    losses: list[float] = []
    briers: list[float] = []
    confidences: list[float] = []
    for row in rows:
        options = row["options"]
        target_index = options.index(row["target"])
        probabilities = row["probabilities"]
        correct.append(float(row["prediction"] == row["target"]))
        losses.append(-math.log(max(probabilities[target_index], 1e-12)))
        briers.append(
            sum(
                (probability - float(index == target_index)) ** 2
                for index, probability in enumerate(probabilities)
            )
        )
        confidences.append(max(probabilities))
    ece = 0.0
    for bucket in range(15):
        members = [
            index
            for index, confidence in enumerate(confidences)
            if bucket / 15 <= confidence < (bucket + 1) / 15
            or (bucket == 14 and confidence == 1.0)
        ]
        if members:
            ece += len(members) / len(rows) * abs(
                sum(correct[index] for index in members) / len(members)
                - sum(confidences[index] for index in members) / len(members)
            )
    return {
        "n": len(rows),
        "accuracy": sum(correct) / len(rows),
        "nll": sum(losses) / len(rows),
        "brier": sum(briers) / len(rows),
        "ece_15_bins": ece,
    }


def summarize_error_support(
    predictions_by_arm: dict[str, list[dict[str, Any]]],
    development_queries: list[dict[str, Any]],
    consensus_rows: list[dict[str, str]],
) -> dict[str, Any]:
    query_by_id = {query["query_id"]: query for query in development_queries}
    if len(query_by_id) != len(development_queries):
        raise ValueError("development cohort contains duplicate query IDs")
    event_ids = {query["event_id"] for query in development_queries}
    event_metadata: dict[str, dict[str, Any]] = {}
    for row in consensus_rows:
        event_id = row.get("CaptureEventID", "")
        if event_id not in event_ids:
            continue
        species = row.get("Species", "").strip().casefold()
        event = event_metadata.setdefault(
            event_id,
            {"num_images": int(row["NumImages"]), "classifications": set(), "species": {}},
        )
        if event["num_images"] != int(row["NumImages"]):
            raise ValueError(f"NumImages conflict for event {event_id}")
        event["classifications"].add(int(row["NumClassifications"]))
        if not species or species in event["species"]:
            raise ValueError(f"duplicate/empty consensus species for {event_id}")
        event["species"][species] = {
            "votes": int(row["NumVotes"]),
            "count": row["Count"].strip(),
        }
    if set(event_metadata) != event_ids:
        raise ValueError("consensus metadata does not cover every development event")
    for event_id, event in event_metadata.items():
        if len(event["classifications"]) != 1:
            raise ValueError(f"event-level classification count varies for {event_id}")
        event["classifications"] = next(iter(event["classifications"]))

    report: dict[str, Any] = {"by_arm_and_task": {}}
    for arm, predictions in predictions_by_arm.items():
        if len({row["query_id"] for row in predictions}) != len(predictions):
            raise ValueError(f"duplicate prediction query ID in {arm}")
        if not {row["query_id"] for row in predictions} <= set(query_by_id):
            raise ValueError(f"prediction contains unknown development query ID in {arm}")
        arm_result: dict[str, Any] = {}
        tasks = {
            query_by_id[row["query_id"]]["task"]
            for row in predictions
        }
        for task in tasks:
            rows = [row for row in predictions if query_by_id[row["query_id"]]["task"] == task]
            expected_ids = {
                query_id
                for query_id, query in query_by_id.items()
                if query["task"] == task
            }
            if {row["query_id"] for row in rows} != expected_ids:
                raise ValueError(
                    f"{arm}/{task} prediction IDs differ from frozen development cohort"
                )
            images_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            target_support_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            species_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            site_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            target_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            species_counts: Counter[str] = Counter()
            target_counts: Counter[str] = Counter()
            target_counts_by_species: dict[str, Counter[str]] = defaultdict(Counter)
            missing_target_support = 0
            for prediction in rows:
                query = query_by_id[prediction["query_id"]]
                event = event_metadata[query["event_id"]]
                images_groups[_bucket_images(event["num_images"])].append(prediction)
                species = query["species"].casefold()
                species_counts[species] += 1
                target_counts[prediction["target"]] += 1
                target_counts_by_species[species][prediction["target"]] += 1
                species_groups[species].append(prediction)
                site_groups[query["site_id"]].append(prediction)
                target_groups[prediction["target"]].append(prediction)
                target_species = event["species"].get(species)
                if target_species is not None:
                    target_support_groups[_bucket_votes(target_species["votes"])].append(
                        prediction
                    )
                else:
                    missing_target_support += 1
                    if task == "presence" and prediction["target"] == "no":
                        target_support_groups[
                            f"event_classifications_{_bucket_votes(event['classifications'])}"
                        ].append(prediction)
                    elif task == "count":
                        raise ValueError(
                            f"count target lacks species row: {query['query_id']}"
                        )
            arm_result[task] = {
                "overall": _metrics(rows),
                "by_event_image_count": {
                    bucket: _metrics(members)
                    for bucket, members in sorted(images_groups.items())
                },
                "by_target_species_vote_support": {
                    bucket: _metrics(members)
                    for bucket, members in sorted(target_support_groups.items())
                },
                "by_species": {
                    species: _metrics(members)
                    for species, members in sorted(species_groups.items())
                },
                "by_site": {
                    site: _metrics(members) for site, members in sorted(site_groups.items())
                },
                "by_target_or_count_bin": {
                    target: _metrics(members)
                    for target, members in sorted(target_groups.items())
                },
                "species_query_counts": dict(sorted(species_counts.items())),
                "target_counts": dict(sorted(target_counts.items())),
                "target_counts_by_species": {
                    species: dict(sorted(counts.items()))
                    for species, counts in sorted(target_counts_by_species.items())
                },
                "predicted_option_counts": dict(
                    sorted(Counter(row["prediction"] for row in rows).items())
                ),
                "queries_without_target_species_vote_record": missing_target_support,
            }
        report["by_arm_and_task"][arm] = arm_result
    return report


def run_diagnostic(
    cohort_path: Path,
    consensus_path: Path,
    run_directory: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic: {output_path}")
    hashes = {
        "cohort_sha256": sha256_file(cohort_path),
        "consensus_sha256": sha256_file(consensus_path),
        "run_config_sha256": sha256_file(run_directory / "config.json"),
    }
    if hashes["cohort_sha256"] != COHORT_SHA256:
        raise ValueError("pinned cohort hash mismatch")
    if hashes["consensus_sha256"] != CONSENSUS_SHA256:
        raise ValueError("pinned consensus hash mismatch")
    if hashes["run_config_sha256"] != RUN_CONFIG_SHA256:
        raise ValueError("pinned run configuration hash mismatch")
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    fit_queries = cohort["folds"]["fit"]["queries"]
    queries = cohort["folds"]["development"]["queries"]
    training_target_counts = {
        task: dict(
            sorted(
                Counter(row["target"] for row in fit_queries if row["task"] == task).items()
            )
        )
        for task in {row["task"] for row in fit_queries}
    }
    development_target_counts = {
        task: dict(
            sorted(Counter(row["target"] for row in queries if row["task"] == task).items())
        )
        for task in {row["task"] for row in queries}
    }
    selected_events = {row["event_id"] for row in queries}
    with consensus_path.open(encoding="utf-8-sig", newline="") as stream:
        selected_consensus = [
            row
            for row in csv.DictReader(stream)
            if row.get("CaptureEventID", "") in selected_events
        ]

    prediction_paths = {
        "presence": run_directory / "presence" / "presence-development-predictions.json",
        "count": run_directory / "count" / "count-development-predictions.json",
        "joint": run_directory / "joint" / "presence-development-predictions.json",
        "joint/count": run_directory / "joint" / "count-development-predictions.json",
    }
    predictions: dict[str, list[dict[str, Any]]] = {}
    prediction_hashes: dict[str, str] = {}
    for label, path in prediction_paths.items():
        relative = path.relative_to(run_directory).as_posix()
        actual_hash = sha256_file(path)
        if actual_hash != PREDICTION_SHA256[relative]:
            raise ValueError(f"prediction hash mismatch: {relative}")
        prediction_hashes[relative] = actual_hash
        arm = "joint" if label == "joint/count" else label
        # Keep task files together under their model arm.
        predictions.setdefault(arm, [])
        predictions[arm].extend(json.loads(path.read_text(encoding="utf-8")))

    report = {
        "schema_version": 1,
        "diagnostic_id": "snapshot-serengeti-development-error-support-20261206",
        "status": "DEVELOPMENT_ONLY_DESCRIPTIVE_DIAGNOSTIC_NOT_CAUSAL",
        "input_hashes": hashes,
        "prediction_hashes": prediction_hashes,
        "scope": {
            "development_query_count": len(queries),
            "fit_query_count": len(fit_queries),
            "publisher_validation_labels_analyzed": False,
            "sealed_audit_used": False,
            "media_opened": False,
            "weights_or_training_changed": False,
            "development_split_used_for_checkpoint_selection": True,
        },
        "support_definitions": {
            "positive_presence_and_count": (
                "NumVotes for the queried species in publisher consensus metadata"
            ),
            "negative_presence": (
                "event-level NumClassifications proxy; absent species have no "
                "direct species vote count"
            ),
            "image_count": "NumImages recorded for the capture event",
            "buckets": {"species_votes": "<10, 10-14, 15+", "images": "1-2, 3, 4+"},
        },
        "target_label_distribution": {
            "fit": training_target_counts,
            "development": development_target_counts,
        },
        "limits": [
            (
                "Metrics are against the same exposed development consensus labels "
                "used for checkpoint selection."
            ),
            (
                "Support strata are descriptive and confounded by species, target class, "
                "count bin, site, and image visibility."
            ),
            "NumVotes is a support indicator, not a probability that a label is correct.",
            (
                "Negative presence labels have no species-specific vote count; event "
                "classifications are only a proxy for annotation effort."
            ),
            "No uncertainty interval or causal claim is made for small strata.",
        ],
        "results": summarize_error_support(predictions, queries, selected_consensus),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run_diagnostic(args.cohort, args.consensus, args.run_directory, args.output),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
