"""Summarize TRAIN-only species support against Snapshot Serengeti expert labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

INPUT_SHA256 = {
    "consensus": "1cffda9c0dbc71596b1d258f569d1c0fc7f46e2bde2e95e9e0378d379b4c5180",
    "gold_standard": "87aa1191eec51049473fe47bfb313838d4a726589236cdd89620ae48634a9501",
    "all_images": "e6e130b76060d19f90fb28ef12ec81fb5a652ac894fa77f5142b2711455558ba",
    "site_split": "769281406407271a9f359c2d48013eb357c88d784f1533beb5ce85f7fcb20d7e",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_inputs(paths: dict[str, Path]) -> dict[str, str]:
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    for name, expected in INPUT_SHA256.items():
        if hashes[name] != expected:
            raise ValueError(f"pinned {name} SHA-256 mismatch")
    return hashes


def _read_train_sites(path: Path) -> tuple[set[str], set[str]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("info", {}).get("description") != (
        "Train/val splits for Snapshot Serengeti camera trap data (seasons 1-6)"
    ):
        raise ValueError("unexpected publisher site split")
    train_list = document["splits"]["train"]
    validation_list = document["splits"]["val"]
    train, validation = set(train_list), set(validation_list)
    if not train or not validation or train & validation:
        raise ValueError("publisher site split is empty or overlapping")
    if len(train) != len(train_list) or len(validation) != len(validation_list):
        raise ValueError("publisher site split contains duplicate sites")
    return train, validation


def _read_train_consensus(path: Path, train_sites: set[str]) -> dict[str, dict[str, Any]]:
    required = {"CaptureEventID", "SiteID", "Species"}
    events: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("consensus CSV is missing required columns")
        for row in reader:
            site = row["SiteID"]
            if site not in train_sites:
                continue
            event_id, species = row["CaptureEventID"], row["Species"].strip()
            if not event_id or not species:
                raise ValueError("empty TRAIN event ID or species")
            event = events.setdefault(event_id, {"site": site, "species": set()})
            if event["site"] != site or species in event["species"]:
                raise ValueError(f"conflicting or duplicate TRAIN consensus row: {event_id}")
            event["species"].add(species)
    return events


def _train_event_sites(
    path: Path, train_event_ids: set[str], train_sites: set[str]
) -> dict[str, str]:
    required = {"CaptureEventID", "URL_Info"}
    sites: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("all_images CSV is missing required columns")
        for row in reader:
            event_id = row["CaptureEventID"]
            if event_id not in train_event_ids:
                continue
            parts = row["URL_Info"].split("/")
            if len(parts) < 4 or not parts[1] or parts[1] not in train_sites:
                raise ValueError(f"invalid or non-TRAIN image path for {event_id}")
            site = parts[1]
            if event_id in sites and sites[event_id] != site:
                raise ValueError(f"TRAIN event maps to multiple sites: {event_id}")
            sites[event_id] = site
    return sites


def _read_train_expert(
    path: Path, train_event_ids: set[str], train_sites_by_event: dict[str, str]
) -> dict[str, dict[str, Any]]:
    required = {"CaptureEventID", "NumSpecies", "Species", "Count"}
    gold: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("expert CSV is missing required columns")
        for row in reader:
            event_id = row["CaptureEventID"]
            if event_id not in train_event_ids:
                continue
            species = row["Species"].strip()
            if not species:
                raise ValueError(f"empty TRAIN expert species: {event_id}")
            try:
                num_species = int(row["NumSpecies"])
            except ValueError as exc:
                raise ValueError(f"invalid TRAIN expert NumSpecies: {event_id}") from exc
            event = gold.setdefault(
                event_id,
                {
                    "site": train_sites_by_event.get(event_id),
                    "num_species": num_species,
                    "species": set(),
                },
            )
            if event["site"] is None:
                raise ValueError(f"TRAIN expert event has no site mapping: {event_id}")
            if event["num_species"] != num_species or species in event["species"]:
                raise ValueError(f"conflicting or duplicate TRAIN expert row: {event_id}")
            event["species"].add(species)
    for event_id, event in gold.items():
        if len(event["species"]) != event["num_species"]:
            raise ValueError(f"expert NumSpecies disagrees with TRAIN rows: {event_id}")
    return gold


def summarize_train_support(
    consensus: dict[str, dict[str, Any]], gold: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    matched_ids = consensus.keys() & gold.keys()
    impossible = {event_id for event_id in matched_ids if "impossible" in gold[event_id]["species"]}
    valid_ids = matched_ids - impossible
    human = {
        event_id
        for event_id in valid_ids
        if "human" in consensus[event_id]["species"] or "human" in gold[event_id]["species"]
    }
    modelable_ids = valid_ids - human
    exact = sum(
        consensus[event_id]["species"] == gold[event_id]["species"]
        for event_id in valid_ids
    )
    per_species: dict[str, dict[str, Any]] = {}
    species_names = sorted(
        set().union(
            *(
                consensus[event_id]["species"] | gold[event_id]["species"]
                for event_id in modelable_ids
            )
        )
        - {"human", "impossible"}
    )
    for species in species_names:
        tp = fp = fn = tn = 0
        gold_positive_sites: set[str] = set()
        for event_id in modelable_ids:
            predicted = species in consensus[event_id]["species"]
            target = species in gold[event_id]["species"]
            if target:
                gold_positive_sites.add(gold[event_id]["site"])
            if predicted and target:
                tp += 1
            elif predicted:
                fp += 1
            elif target:
                fn += 1
            else:
                tn += 1
        per_species[species] = {
            "expert_positive_events": tp + fn,
            "expert_positive_sites": len(gold_positive_sites),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "positive_precision": tp / (tp + fp) if tp + fp else None,
            "positive_recall": tp / (tp + fn) if tp + fn else None,
        }
    return {
        "train_consensus_events": len(consensus),
        "train_expert_events": len(gold),
        "matched_train_events": len(matched_ids),
        "impossible_expert_events_excluded": len(impossible),
        "human_events_excluded_from_modelable_overlap": len(human),
        "valid_expert_event_comparisons": len(valid_ids),
        "exact_species_set_matches": exact,
        "exact_species_set_match_rate": exact / len(valid_ids) if valid_ids else None,
        "modelable_expert_events": len(modelable_ids),
        "modelable_site_count": len({gold[event_id]["site"] for event_id in modelable_ids}),
        "species_support": per_species,
        "interpretation_limit": (
            "Expert-overlap rows are a source subset, not a random sample or "
            "independent model evaluation; "
            "per-species counts describe annotation concordance, not model accuracy."
        ),
    }


def run_audit(
    consensus_path: Path,
    expert_path: Path,
    all_images_path: Path,
    site_split_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    paths = {
        "consensus": consensus_path,
        "gold_standard": expert_path,
        "all_images": all_images_path,
        "site_split": site_split_path,
    }
    hashes = _verify_inputs(paths)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {output_path}")
    train_sites, validation_sites = _read_train_sites(site_split_path)
    consensus = _read_train_consensus(consensus_path, train_sites)
    site_by_event = _train_event_sites(all_images_path, set(consensus), train_sites)
    gold = _read_train_expert(expert_path, set(consensus), site_by_event)
    result = {
        "schema_version": 1,
        "status": "TRAIN_ONLY_EXPERT_LABEL_SUPPORT_AUDIT",
        "publisher_train_sites": len(train_sites),
        "publisher_validation_sites_count_only": len(validation_sites),
        "validation_labels_loaded": False,
        "sealed_audit_loaded": False,
        "input_sha256": hashes,
        "metrics": summarize_train_support(consensus, gold),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--all-images", type=Path, required=True)
    parser.add_argument("--site-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run_audit(args.consensus, args.expert, args.all_images, args.site_split, args.output),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
