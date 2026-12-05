"""Audit Snapshot Serengeti consensus quality against expert labels by site split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CONSENSUS_MD5 = "5ed2d32fd09127c178cf9dca8ccfd623"
GOLD_MD5 = "828ce2f6689edc9215b93c8f51f874f5"
ALL_IMAGES_MD5 = "5c43ea0a949a32a3c5b645309cd66537"
SPLIT_SHA256 = "769281406407271a9f359c2d48013eb357c88d784f1533beb5ce85f7fcb20d7e"
SEARCH_EFFORT_MD5 = "27cb42f3feaa0642b17cbde24ba15fbd"
COUNT_BINS = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11-50", "51+")
BEHAVIOR_COLUMNS = ("Standing", "Resting", "Moving", "Eating", "Interacting", "Babies")


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_site_split(path: Path) -> tuple[set[str], set[str]]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLIT_SHA256:
        raise ValueError("publisher train/validation split SHA-256 mismatch")
    document = json.loads(raw)
    if document.get("info", {}).get("description") != (
        "Train/val splits for Snapshot Serengeti camera trap data (seasons 1-6)"
    ):
        raise ValueError("unexpected publisher split description")
    train = set(document["splits"]["train"])
    validation = set(document["splits"]["val"])
    if not train or not validation or train & validation:
        raise ValueError("publisher location split is empty or overlapping")
    if len(train) != len(document["splits"]["train"]) or len(validation) != len(
        document["splits"]["val"]
    ):
        raise ValueError("publisher location split contains duplicate sites")
    return train, validation


def _check_search_effort(path: Path, expected_sites: set[str]) -> dict[str, Any]:
    if file_hash(path, "md5") != SEARCH_EFFORT_MD5:
        raise ValueError("pinned search_effort.csv MD5 mismatch")
    sites: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Site ID", "Start date", "End date"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("search_effort.csv is missing required columns")
        for row in reader:
            sites.add(row["Site ID"])
    if sites != expected_sites:
        raise ValueError("official split sites do not exactly match search_effort sites")
    return {"sites": len(sites), "split_site_identity_match": True}


def _read_consensus(path: Path, site_split: dict[str, str]) -> dict[str, dict[str, Any]]:
    if file_hash(path, "md5") != CONSENSUS_MD5:
        raise ValueError("pinned consensus_data.csv MD5 mismatch")
    events: dict[str, dict[str, Any]] = {}
    required = {
        "CaptureEventID",
        "SiteID",
        "NumImages",
        "NumSpecies",
        "Species",
        "NumClassifications",
        "NumVotes",
        "Evenness",
        "LocationX",
        "LocationY",
        "Count",
        *BEHAVIOR_COLUMNS,
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("consensus_data.csv is missing required columns")
        for row in reader:
            event_id = row["CaptureEventID"]
            site = row["SiteID"]
            if not event_id or site not in site_split:
                raise ValueError("consensus row has an empty ID or unknown site")
            try:
                num_species = int(row["NumSpecies"])
                num_images = int(row["NumImages"])
                n_classifications = int(row["NumClassifications"])
                n_votes = int(row["NumVotes"])
                evenness = float(row["Evenness"])
                behaviors = {name: float(row[name]) for name in BEHAVIOR_COLUMNS}
                location = (float(row["LocationX"]), float(row["LocationY"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid numeric consensus field for {event_id}") from exc
            if num_species < 1 or num_images < 1 or n_classifications < 1 or n_votes < 0:
                raise ValueError(f"invalid consensus count for {event_id}")
            count_bin = row["Count"].strip()
            if count_bin not in COUNT_BINS:
                raise ValueError(f"invalid consensus count bin for {event_id}: {count_bin}")
            if any(not 0.0 <= value <= 1.0 for value in behaviors.values()):
                raise ValueError(f"invalid consensus behavior fraction for {event_id}")
            event = events.setdefault(
                event_id,
                {
                    "site": site,
                    "split": site_split[site],
                    "num_species": num_species,
                    "num_images": num_images,
                    "species": set(),
                    "votes": [],
                    "classifications": [],
                    "evenness": [],
                    "labels": {},
                    "locations": set(),
                },
            )
            if (
                event["site"] != site
                or event["num_species"] != num_species
                or event["num_images"] != num_images
            ):
                raise ValueError(f"capture event identity/NumSpecies conflict: {event_id}")
            species = row["Species"].strip()
            if not species or species in event["species"]:
                raise ValueError(f"empty or duplicate consensus species for {event_id}")
            event["species"].add(species)
            event["locations"].add(location)
            event["labels"][species] = {"count": count_bin, "behaviors": behaviors}
            event["votes"].append(n_votes)
            event["classifications"].append(n_classifications)
            event["evenness"].append(evenness)
    for event_id, event in events.items():
        if len(event["species"]) != event["num_species"]:
            raise ValueError(f"NumSpecies disagrees with rows for {event_id}")
        if len(event["locations"]) > 1:
            raise ValueError(f"capture event has inconsistent site coordinates: {event_id}")
    return events


def _read_gold(path: Path) -> dict[str, dict[str, Any]]:
    if file_hash(path, "md5") != GOLD_MD5:
        raise ValueError("pinned gold_standard_data.csv MD5 mismatch")
    required = {"CaptureEventID", "NumSpecies", "Species", "Count"}
    gold: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("gold_standard_data.csv is missing required columns")
        for row in reader:
            event_id = row["CaptureEventID"]
            try:
                num_species = int(row["NumSpecies"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid expert NumSpecies for {event_id}") from exc
            species = row["Species"].strip()
            event = gold.setdefault(
                event_id,
                {"num_species": num_species, "species": set(), "counts": {}},
            )
            if event["num_species"] != num_species or not species or species in event["species"]:
                raise ValueError(f"invalid or conflicting expert rows for {event_id}")
            event["species"].add(species)
            event["counts"][species] = row["Count"].strip()
    for event_id, event in gold.items():
        if len(event["species"]) != event["num_species"]:
            raise ValueError(f"expert NumSpecies disagrees with rows for {event_id}")
    return gold


def _map_gold_sites(
    path: Path, gold: dict[str, dict[str, Any]], site_split: dict[str, str]
) -> dict[str, int]:
    if file_hash(path, "md5") != ALL_IMAGES_MD5:
        raise ValueError("pinned all_images.csv MD5 mismatch")
    unresolved = set(gold)
    required = {"CaptureEventID", "URL_Info"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("all_images.csv is missing required columns")
        for row in reader:
            event_id = row["CaptureEventID"]
            if event_id not in gold:
                continue
            parts = row["URL_Info"].split("/")
            if len(parts) < 4 or not parts[1]:
                raise ValueError(f"unparseable image path for expert event {event_id}")
            site = parts[1]
            if site not in site_split:
                raise ValueError(f"expert event maps to site outside publisher split: {event_id}")
            previous = gold[event_id].get("site")
            if previous is not None and previous != site:
                raise ValueError(f"expert capture event crosses sites: {event_id}")
            gold[event_id]["site"] = site
            gold[event_id]["split"] = site_split[site]
            unresolved.discard(event_id)
    return {
        "expert_gold_events": len(gold),
        "expert_events_mapped_to_site": len(gold) - len(unresolved),
        "expert_events_missing_from_image_index": len(unresolved),
    }


def _summarize_split(
    split: str,
    events: dict[str, dict[str, Any]],
    gold: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    selected = {key: value for key, value in events.items() if value["split"] == split}
    sites = {value["site"] for value in selected.values()}
    human_events = {key for key, value in selected.items() if "human" in value["species"]}
    human_only_events = {key for key in human_events if selected[key]["species"] == {"human"}}
    species_events: dict[str, set[str]] = defaultdict(set)
    event_species_counts = Counter()
    vote_counts = Counter()
    classification_counts = Counter()
    consensus_count_bins = Counter()
    behavior_values: dict[str, list[float]] = {name: [] for name in BEHAVIOR_COLUMNS}
    evenness_values: list[float] = []
    for event_id, event in selected.items():
        event_species_counts[str(len(event["species"]))] += 1
        for name in event["species"]:
            species_events[name].add(event_id)
            consensus_count_bins.update((event["labels"][name]["count"],))
            for behavior, value in event["labels"][name]["behaviors"].items():
                behavior_values[behavior].append(value)
        vote_counts.update(event["votes"])
        classification_counts.update(event["classifications"])
        evenness_values.extend(event["evenness"])
    gold_selected = {key: value for key, value in gold.items() if value.get("split") == split}
    matched_gold = {key: value for key, value in gold_selected.items() if key in events}
    valid_gold = {
        key: value for key, value in matched_gold.items() if "impossible" not in value["species"]
    }
    exact = sum(events[key]["species"] == value["species"] for key, value in valid_gold.items())
    jaccard_sum = sum(
        len(events[key]["species"] & value["species"])
        / len(events[key]["species"] | value["species"])
        for key, value in valid_gold.items()
    )
    intersection = sum(
        len(events[key]["species"] & value["species"]) for key, value in valid_gold.items()
    )
    expert_species = sum(len(value["species"]) for value in valid_gold.values())
    consensus_species = sum(len(events[key]["species"]) for key in valid_gold)
    count_matches: list[tuple[str, str]] = []
    count_missing = 0
    for event_id, expert in valid_gold.items():
        for species, expert_bin in expert["counts"].items():
            consensus_label = events[event_id]["labels"].get(species)
            if not expert_bin or consensus_label is None:
                count_missing += 1
                continue
            count_matches.append((consensus_label["count"], expert_bin))
    exact_count = sum(prediction == target for prediction, target in count_matches)
    adjacent_count = sum(
        abs(COUNT_BINS.index(prediction) - COUNT_BINS.index(target)) <= 1
        for prediction, target in count_matches
    )
    single_species_count_matches = [
        (prediction, target)
        for event_id, expert in valid_gold.items()
        if len(expert["species"]) == 1
        for species, target in expert["counts"].items()
        if target and species in events[event_id]["labels"]
        for prediction in (events[event_id]["labels"][species]["count"],)
    ]
    return {
        "sites_with_consensus_events": len(sites),
        "consensus_capture_events": len(selected),
        "consensus_species_labels": sum(len(value["species"]) for value in selected.values()),
        "consensus_count_bin_per_species_label": {
            name: consensus_count_bins[name] for name in COUNT_BINS
        },
        "privacy_safe_event_exclusion_support": {
            "events_with_human_label": len(human_events),
            "human_only_events": len(human_only_events),
            "mixed_human_and_wildlife_events": len(human_events - human_only_events),
            "events_retained_if_all_human_tagged_events_excluded": len(selected)
            - len(human_events),
            "species_label_rows_removed_under_that_policy": sum(
                len(selected[key]["species"]) for key in human_events
            ),
            "species_label_rows_retained_under_that_policy": sum(
                len(value["species"]) for key, value in selected.items() if key not in human_events
            ),
            "images_removed_under_that_policy": sum(
                int(selected[key].get("num_images", 0)) for key in human_events
            ),
            "policy": (
                "exclude every event containing a human annotation, not only the human label row"
            ),
        },
        "behavior_consensus_fraction_support": {
            name: {
                "species_event_rows": len(values),
                "mean_fraction": sum(values) / len(values) if values else None,
                "fraction_at_least_0_5": sum(value >= 0.5 for value in values) / len(values)
                if values
                else None,
                "fraction_at_least_0_8": sum(value >= 0.8 for value in values) / len(values)
                if values
                else None,
            }
            for name, values in behavior_values.items()
        },
        "events_by_number_of_species": dict(sorted(event_species_counts.items())),
        "species_support": {
            name: {"events": len(ids), "sites": len({selected[key]["site"] for key in ids})}
            for name, ids in sorted(species_events.items())
        },
        "consensus_vote_count_per_species_label": dict(sorted(vote_counts.items())),
        "classifications_per_species_label": dict(sorted(classification_counts.items())),
        "mean_evenness_per_species_label": (
            sum(evenness_values) / len(evenness_values) if evenness_values else None
        ),
        "expert_gold_events": len(gold_selected),
        "expert_gold_events_missing_consensus": len(gold_selected) - len(matched_gold),
        "expert_impossible_events": sum(
            "impossible" in value["species"] for value in gold_selected.values()
        ),
        "expert_events_with_consensus_exact_match_excluding_impossible": exact,
        "expert_events_compared_excluding_impossible": len(valid_gold),
        "expert_species_set_precision": (
            intersection / consensus_species if consensus_species else None
        ),
        "expert_species_set_recall": intersection / expert_species if expert_species else None,
        "expert_species_set_micro_f1": (
            2 * intersection / (consensus_species + expert_species)
            if consensus_species + expert_species
            else None
        ),
        "expert_event_exact_set_match_rate": exact / len(valid_gold) if valid_gold else None,
        "expert_event_mean_species_set_jaccard": (
            jaccard_sum / len(valid_gold) if valid_gold else None
        ),
        "expert_events_with_any_human_label": sum(
            "human" in value["species"] for value in gold_selected.values()
        ),
        "expert_count_bin_agreement": {
            "matched_species_event_pairs": len(count_matches),
            "unmatched_or_missing_count_pairs": count_missing,
            "exact_bin_matches": exact_count,
            "exact_bin_accuracy": exact_count / len(count_matches) if count_matches else None,
            "within_one_ordinal_bin_matches": adjacent_count,
            "within_one_ordinal_bin_accuracy": (
                adjacent_count / len(count_matches) if count_matches else None
            ),
            "single_species_event_pairs": len(single_species_count_matches),
            "single_species_exact_bin_accuracy": (
                sum(a == b for a, b in single_species_count_matches)
                / len(single_species_count_matches)
                if single_species_count_matches
                else None
            ),
            "single_species_within_one_ordinal_bin_accuracy": (
                sum(
                    abs(COUNT_BINS.index(a) - COUNT_BINS.index(b)) <= 1
                    for a, b in single_species_count_matches
                )
                / len(single_species_count_matches)
                if single_species_count_matches
                else None
            ),
            "warning": (
                "Counts are ordinal categories; the 11-50 and 51+ bins are wide, "
                "and this is source-label agreement, not model quality."
            ),
        },
    }


def run_audit(
    consensus_path: Path,
    gold_path: Path,
    all_images_path: Path,
    split_path: Path,
    search_effort_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    train_sites, validation_sites = _read_site_split(split_path)
    site_split = {site: "train" for site in train_sites}
    site_split.update({site: "validation" for site in validation_sites})
    search_receipt = _check_search_effort(search_effort_path, set(site_split))
    events = _read_consensus(consensus_path, site_split)
    site_points: dict[str, set[tuple[float, float]]] = defaultdict(set)
    for event in events.values():
        site_points[event["site"]].update(event["locations"])
    site_centroids = {
        site: (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        )
        for site, points in site_points.items()
    }
    train_sites_present = {
        site for site, split in site_split.items() if split == "train" and site in site_centroids
    }
    validation_sites_present = {
        site
        for site, split in site_split.items()
        if split == "validation" and site in site_centroids
    }
    if train_sites_present != train_sites or validation_sites_present != validation_sites:
        raise ValueError("site coordinates are missing for one or more split sites")
    nearest_validation_distances = [
        min(
            math.dist(site_centroids[validation_site], site_centroids[train_site])
            for train_site in train_sites_present
        )
        for validation_site in validation_sites_present
    ]
    nearest_validation_distances.sort()
    gold = _read_gold(gold_path)
    gold_mapping = _map_gold_sites(all_images_path, gold, site_split)
    by_split = {split: _summarize_split(split, events, gold) for split in ("train", "validation")}
    report: dict[str, Any] = {
        "status": "PUBLIC_SITE_SPLIT_TRAIN_VALIDATION_DATA_QUALITY_AUDIT_NOT_BLIND",
        "source": {
            "dataset": "Snapshot Serengeti seasons 1-6",
            "doi": "10.5061/dryad.5pt92",
            "zenodo_mirror": "https://zenodo.org/records/5026386",
            "metadata_and_labels_license": "CC0-1.0",
            "image_license": "CC-BY-4.0 per Snapshot Serengeti/Zooniverse project page",
            "consensus_md5": CONSENSUS_MD5,
            "consensus_sha256": file_hash(consensus_path, "sha256"),
            "gold_standard_md5": GOLD_MD5,
            "gold_standard_sha256": file_hash(gold_path, "sha256"),
            "all_images_md5": ALL_IMAGES_MD5,
            "all_images_sha256": file_hash(all_images_path, "sha256"),
            "site_split_sha256": SPLIT_SHA256,
            "search_effort_md5": SEARCH_EFFORT_MD5,
        },
        "split": {
            "policy": (
                "publisher train/validation split by camera SiteID; "
                "every sequence stays with its site"
            ),
            "train_sites": len(train_sites),
            "validation_sites": len(validation_sites),
            "site_overlap": len(train_sites & validation_sites),
            "search_effort_reconciliation": search_receipt,
            "expert_gold_site_mapping": gold_mapping,
            "spatial_separation_utm_meters": {
                "coordinate_reference": (
                    "LocationX/LocationY from source consensus; UTM zone 36S, Arc1960"
                ),
                "sites_with_multiple_distinct_coordinates": sum(
                    len(points) > 1 for points in site_points.values()
                ),
                "maximum_within_site_coordinate_spread_meters": max(
                    (
                        math.dist(first, second)
                        for points in site_points.values()
                        for first in points
                        for second in points
                    ),
                    default=0.0,
                ),
                "minimum_validation_to_train_site_distance_meters": nearest_validation_distances[0],
                "median_validation_nearest_train_distance_meters": nearest_validation_distances[
                    len(nearest_validation_distances) // 2
                ],
                "validation_sites_within_1000m_of_train": sum(
                    distance < 1000 for distance in nearest_validation_distances
                ),
                "validation_sites_within_1500m_of_train": sum(
                    distance < 1500 for distance in nearest_validation_distances
                ),
                "validation_sites_within_2000m_of_train": sum(
                    distance < 2000 for distance in nearest_validation_distances
                ),
            },
            "public_validation_exposed": True,
            "blind_or_sealed_audit": False,
        },
        "by_split": by_split,
        "limits": [
            "This is image/camera-trap data, not an audio/video/sensor fusion result.",
            "The validation labels are public development data and are not a blind audit.",
            "Only 46 camera sites are in validation; group-level uncertainty is low power.",
            (
                "Gold-standard expert labels were returned in a public source preview during "
                "this audit; treat them as exposed development data."
            ),
            (
                "The source benchmark has known historical public exposure; encoder pretraining "
                "overlap is unknown."
            ),
            (
                "Image-level classification would misrepresent multi-species events; preserve "
                "the multi-label set target."
            ),
            (
                "Human-label events are counted for source quality but are not admitted to "
                "modeling until a privacy-safe image policy is fixed."
            ),
        ],
        "media": {"images_downloaded": False, "model_loaded": False, "gpu_used": False},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--gold-standard", type=Path, required=True)
    parser.add_argument("--all-images", type=Path, required=True)
    parser.add_argument("--site-split", type=Path, required=True)
    parser.add_argument("--search-effort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run_audit(
                args.consensus,
                args.gold_standard,
                args.all_images,
                args.site_split,
                args.search_effort,
                args.output,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
