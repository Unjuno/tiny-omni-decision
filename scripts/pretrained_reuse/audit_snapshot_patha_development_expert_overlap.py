"""One-shot, post-hoc comparison of fixed Path A development predictions to expert labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

PINNED_SHA256 = {
    "consensus": "1cffda9c0dbc71596b1d258f569d1c0fc7f46e2bde2e95e9e0378d379b4c5180",
    "expert": "87aa1191eec51049473fe47bfb313838d4a726589236cdd89620ae48634a9501",
    "all_images": "e6e130b76060d19f90fb28ef12ec81fb5a652ac894fa77f5142b2711455558ba",
    "site_split": "769281406407271a9f359c2d48013eb357c88d784f1533beb5ce85f7fcb20d7e",
    "cohort": "6999f4c0c7ac13c0225d5cb8b28a7ac7db8afdcbb0792e41b4fe8dd394173724",
    "predictions": "e6c67ee17572dae25bfeda86a91c4671a98102c6421d305e8b89745bbf4f4b68",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_species(value: str) -> str:
    normalized = value.strip().casefold()
    if not normalized:
        raise ValueError("empty species label")
    return normalized


def _pinned_hashes(paths: dict[str, Path]) -> dict[str, str]:
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    for name, expected in PINNED_SHA256.items():
        if hashes.get(name) != expected:
            raise ValueError(f"pinned {name} SHA-256 mismatch")
    return hashes


def validate_full_event_coverage(
    predicted_event_ids: set[str], cohort_event_ids: set[str]
) -> None:
    if predicted_event_ids != cohort_event_ids:
        raise ValueError("predictions do not cover the full frozen development event set")


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize paired binary predictions without exposing record identities."""
    if not rows:
        raise ValueError("no expert-overlap development predictions")
    output: dict[str, Any] = {}
    for species in sorted({str(row["species"]) for row in rows}):
        selected = [row for row in rows if row["species"] == species]
        n = len(selected)
        expert_correct = consensus_correct = disagreements = 0
        brier_sum = nll_sum = 0.0
        sites: set[str] = set()
        for row in selected:
            target = int(bool(row["expert_target"]))
            consensus_target = int(bool(row["consensus_target"]))
            probability = float(row["yes_probability"])
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError("invalid yes probability")
            predicted = probability >= 0.5
            expert_correct += int(predicted == bool(target))
            consensus_correct += int(predicted == bool(consensus_target))
            disagreements += int(target != consensus_target)
            brier_sum += (probability - target) ** 2
            nll_sum -= target * math.log(max(probability, 1e-12))
            nll_sum -= (1 - target) * math.log(max(1 - probability, 1e-12))
            sites.add(str(row["site_id"]))
        output[species] = {
            "n": n,
            "site_count": len(sites),
            "accuracy_vs_expert": expert_correct / n,
            "accuracy_vs_consensus": consensus_correct / n,
            "expert_consensus_disagreements": disagreements,
            "mean_brier_vs_expert": brier_sum / n,
            "mean_nll_vs_expert": nll_sum / n,
        }
    return output


def _read_site_split(path: Path) -> tuple[set[str], set[str]]:
    split = json.loads(path.read_text(encoding="utf-8"))
    train = split["splits"]["train"]
    publisher_validation = split["splits"]["val"]
    train_sites, validation_sites = set(train), set(publisher_validation)
    if not train_sites or train_sites & validation_sites:
        raise ValueError("invalid publisher site split")
    return train_sites, validation_sites


def _read_site_mapping(path: Path, event_ids: set[str], train_sites: set[str]) -> dict[str, str]:
    sites: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            event_id = row["CaptureEventID"]
            if event_id not in event_ids:
                continue
            parts = row["URL_Info"].split("/")
            if len(parts) < 4 or parts[1] not in train_sites:
                raise ValueError(f"event has invalid publisher TRAIN site: {event_id}")
            if event_id in sites and sites[event_id] != parts[1]:
                raise ValueError(f"event maps to multiple sites: {event_id}")
            sites[event_id] = parts[1]
    return sites


def run_audit(
    *,
    consensus_path: Path,
    expert_path: Path,
    all_images_path: Path,
    site_split_path: Path,
    cohort_path: Path,
    predictions_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    paths = {
        "consensus": consensus_path,
        "expert": expert_path,
        "all_images": all_images_path,
        "site_split": site_split_path,
        "cohort": cohort_path,
        "predictions": predictions_path,
    }
    hashes = _pinned_hashes(paths)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite audit result: {output_path}")
    train_sites, _ = _read_site_split(site_split_path)
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    development_queries = cohort["folds"]["development"]["queries"]
    development_sites: dict[str, str] = {}
    for row in development_queries:
        if row["task"] != "presence":
            continue
        event_id, site_id = row["event_id"], row["site_id"]
        if site_id not in train_sites:
            raise ValueError("internal development cohort contains a non-TRAIN site")
        if event_id in development_sites and development_sites[event_id] != site_id:
            raise ValueError("internal development cohort has conflicting event/site IDs")
        development_sites[event_id] = site_id
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    if len(predictions) != 2048:
        raise ValueError("unexpected fixed development prediction count")
    event_ids: set[str] = set()
    seen_queries: set[str] = set()
    for row in predictions:
        if (
            not str(row["query_id"]).startswith("development:presence:")
            or row["options"] != ["no", "yes"]
            or row["target"] not in row["options"]
            or row["site_id"] not in train_sites
            or row["query_id"] in seen_queries
        ):
            raise ValueError("predictions are not the fixed TRAIN-site development task")
        seen_queries.add(row["query_id"])
        event_ids.add(row["event_id"])
        if development_sites.get(row["event_id"]) != row["site_id"]:
            raise ValueError("prediction row is not in the pinned development cohort")
    validate_full_event_coverage(event_ids, set(development_sites))
    site_by_event = _read_site_mapping(all_images_path, event_ids, train_sites)
    for row in predictions:
        if site_by_event.get(row["event_id"]) != row["site_id"]:
            raise ValueError("prediction event/site does not match pinned source metadata")

    consensus: dict[str, set[str]] = defaultdict(set)
    with consensus_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            event_id = row["CaptureEventID"]
            if event_id in event_ids:
                if row["SiteID"] != site_by_event[event_id]:
                    raise ValueError("consensus event/site mismatch")
                consensus[event_id].add(_normalize_species(row["Species"]))

    expert: dict[str, dict[str, Any]] = {}
    with expert_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            event_id = row["CaptureEventID"]
            if event_id not in event_ids:
                continue
            item = expert.setdefault(
                event_id, {"num_species": int(row["NumSpecies"]), "species": set()}
            )
            species = _normalize_species(row["Species"])
            if item["num_species"] != int(row["NumSpecies"]) or species in item["species"]:
                raise ValueError("duplicate or conflicting expert event row")
            item["species"].add(species)
    for item in expert.values():
        if len(item["species"]) != item["num_species"]:
            raise ValueError("expert NumSpecies count mismatch")

    modelable = {
        event_id
        for event_id, item in expert.items()
        if event_id in consensus
        and "human" not in item["species"]
        and "impossible" not in item["species"]
        and "human" not in consensus[event_id]
    }
    paired_rows = []
    for row in predictions:
        event_id = row["event_id"]
        if event_id not in modelable:
            continue
        species = _normalize_species(row["species"])
        consensus_target = species in consensus[event_id]
        if row["target"] != ("yes" if consensus_target else "no"):
            raise ValueError("saved prediction target differs from pinned consensus")
        probabilities = row["probabilities"]
        if len(probabilities) != 2:
            raise ValueError("saved prediction has invalid probability vector")
        paired_rows.append(
            {
                "species": species,
                "site_id": row["site_id"],
                "expert_target": species in expert[event_id]["species"],
                "consensus_target": consensus_target,
                "yes_probability": float(probabilities[1]),
            }
        )
    if len(paired_rows) != 19:
        raise ValueError("expert overlap changed from the frozen one-shot audit")
    metrics = summarize_rows(paired_rows)
    total = len(paired_rows)
    pooled = {
        "n": total,
        "accuracy_vs_expert": sum(
            row["n"] * row["accuracy_vs_expert"] for row in metrics.values()
        )
        / total,
        "accuracy_vs_consensus": sum(
            row["n"] * row["accuracy_vs_consensus"] for row in metrics.values()
        )
        / total,
        "expert_consensus_disagreement_rate": sum(
            row["expert_consensus_disagreements"] for row in metrics.values()
        )
        / total,
        "mean_brier_vs_expert": sum(
            row["n"] * row["mean_brier_vs_expert"] for row in metrics.values()
        )
        / total,
        "mean_nll_vs_expert": sum(
            row["n"] * row["mean_nll_vs_expert"] for row in metrics.values()
        )
        / total,
    }
    return {
        "schema_version": 1,
        "status": "POSTHOC_TRAIN_DEVELOPMENT_EXPERT_OVERLAP_AUDIT",
        "interpretation": (
            "Only 19 modelable expert events overlap the already-used internal "
            "development predictions. "
            "The checkpoint was selected on consensus labels from this same development cohort. "
            "This is a sparse post-hoc data-quality diagnostic, not an independent evaluation or "
            "checkpoint-selection metric."
        ),
        "publisher_train_development_prediction_rows": len(predictions),
        "unique_development_events": len(event_ids),
        "development_cohort_sha256": hashes["cohort"],
        "modelable_expert_overlap_events": len(modelable),
        "evaluated_presence_queries": len(paired_rows),
        "evaluated_site_groups": len({row["site_id"] for row in paired_rows}),
        "pooled": pooled,
        "expert_consensus_disagreements_on_evaluated_queries": sum(
            item["expert_consensus_disagreements"] for item in metrics.values()
        ),
        "input_sha256": hashes,
        "per_species": metrics,
        "publisher_validation_labels_loaded": False,
        "sealed_audit_loaded": False,
        "saved_model_predictions_loaded": True,
        "checkpoint_loaded": False,
        "media_loaded": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--all-images", type=Path, required=True)
    parser.add_argument("--site-split", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(
        consensus_path=args.consensus,
        expert_path=args.expert,
        all_images_path=args.all_images,
        site_split_path=args.site_split,
        cohort_path=args.cohort,
        predictions_path=args.predictions,
        output_path=args.output,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
