"""Audit LILA Snapshot Serengeti COCO metadata against pinned site/event labels."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EXPECTED_SPLIT_SHA256 = "769281406407271a9f359c2d48013eb357c88d784f1533beb5ce85f7fcb20d7e"
EXPECTED_CONSENSUS_MD5 = "5ed2d32fd09127c178cf9dca8ccfd623"
EXPECTED_ALL_IMAGES_SHA256 = "e6e130b76060d19f90fb28ef12ec81fb5a652ac894fa77f5142b2711455558ba"
SEASONS = tuple(f"SnapshotSerengetiS{season:02d}.json.zip" for season in range(1, 7))
BEHAVIORS = ("standing", "resting", "moving", "eating", "interacting", "young_present")


def _canonical_species(name: str) -> str:
    normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
    return {"monkeyvervet": "vervetmonkey"}.get(normalized, normalized)


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_split(path: Path) -> tuple[set[str], set[str]]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_SPLIT_SHA256:
        raise ValueError("publisher site split SHA-256 mismatch")
    split = json.loads(raw)["splits"]
    train = set(split["train"])
    validation = set(split["val"])
    if not train or not validation or train & validation:
        raise ValueError("publisher site split is empty or overlapping")
    return train, validation


def read_consensus(path: Path) -> dict[str, dict[str, Any]]:
    if file_hash(path, "md5") != EXPECTED_CONSENSUS_MD5:
        raise ValueError("pinned consensus metadata MD5 mismatch")
    import csv

    result: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            event, site = row["CaptureEventID"], row["SiteID"]
            previous = result.setdefault(
                event, {"site": site, "species": set(), "species_targets": {}}
            )
            if previous["site"] != site:
                raise ValueError(f"source event maps to multiple sites: {event}")
            previous["species"].add(row["Species"])
            target = {
                "count": row["Count"],
                "behaviors": {
                    "standing": row["Standing"],
                    "resting": row["Resting"],
                    "moving": row["Moving"],
                    "eating": row["Eating"],
                    "interacting": row["Interacting"],
                    "young_present": row["Babies"],
                },
            }
            species_key = _canonical_species(row["Species"])
            previous_target = previous["species_targets"].setdefault(species_key, target)
            if previous_target != target:
                raise ValueError(f"source species target conflicts within event: {event}")
    return result


def read_image_index(path: Path) -> dict[str, set[str]]:
    if file_hash(path, "sha256") != EXPECTED_ALL_IMAGES_SHA256:
        raise ValueError("pinned all_images.csv SHA-256 mismatch")
    import csv

    result: dict[str, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            event = row["CaptureEventID"]
            image_path = row["URL_Info"].replace("\\", "/")
            if not event or not image_path:
                raise ValueError("all_images.csv row missing event or URL_Info")
            result[event].add(image_path)
    return dict(result)


def _load_season(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != 1 or not names[0].endswith(".json") or Path(names[0]).name != names[0]:
            raise ValueError(f"unexpected COCO metadata archive contents: {path.name}")
        with archive.open(names[0]) as stream:
            data = json.load(stream)
    required = {"info", "images", "annotations", "categories"}
    if not required.issubset(data):
        raise ValueError(f"COCO metadata missing keys: {path.name}")
    if data["info"].get("version") != "2.0":
        raise ValueError(f"unexpected COCO metadata version: {path.name}")
    return data


def _audit_season(
    data: dict[str, Any],
    filename: str,
    train_sites: set[str],
    validation_sites: set[str],
    source_events: dict[str, dict[str, Any]],
    source_images: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    categories = {item["id"]: item["name"] for item in data["categories"]}
    images: dict[str, dict[str, Any]] = {}
    sequences: dict[str, dict[str, Any]] = {}
    image_ids_by_sequence: dict[str, set[str]] = defaultdict(set)
    image_paths_by_sequence: dict[str, set[str]] = defaultdict(set)
    for image in data["images"]:
        image_id = image["id"]
        sequence = image.get("seq_id")
        site = image.get("location")
        if not image_id or not sequence or not site:
            raise ValueError(f"image row missing ID/sequence/site in {filename}")
        if image_id in images:
            raise ValueError(f"duplicate image ID in {filename}: {image_id}")
        if site not in train_sites | validation_sites:
            raise ValueError(f"image has unknown split site {site} in {filename}")
        previous = sequences.setdefault(sequence, {"site": site, "split": None})
        if previous["site"] != site:
            raise ValueError(f"sequence crosses sites in {filename}: {sequence}")
        split = "train" if site in train_sites else "validation"
        if previous["split"] not in (None, split):
            raise ValueError(f"sequence crosses splits in {filename}: {sequence}")
        previous["split"] = split
        images[image_id] = image
        image_ids_by_sequence[sequence].add(image_id)
        if image.get("file_name"):
            image_paths_by_sequence[sequence].add(image["file_name"].replace("\\", "/"))

    category_by_sequence: dict[str, set[str]] = defaultdict(set)
    subjects_by_sequence: dict[str, set[str]] = defaultdict(set)
    categories_by_subject: dict[str, set[str]] = defaultdict(set)
    sequences_by_subject: dict[str, set[str]] = defaultdict(set)
    subject_sites: dict[str, str] = {}
    category_sequence_support: dict[str, Counter[str]] = {
        "train": Counter(),
        "validation": Counter(),
    }
    split_subjects: dict[str, set[str]] = {"train": set(), "validation": set()}
    count_bins: dict[str, Counter[str]] = {"train": Counter(), "validation": Counter()}
    behavior_values: dict[str, dict[str, list[float]]] = {
        "train": {name: [] for name in BEHAVIORS},
        "validation": {name: [] for name in BEHAVIORS},
    }
    annotation_keys: set[tuple[str, str, int]] = set()
    label_by_subject_category: dict[tuple[str, str, int], set[tuple[Any, ...]]] = defaultdict(set)
    event_site_mismatch: set[str] = set()
    source_species_match: Counter[str] = Counter()
    source_species_mismatch: Counter[str] = Counter()
    wildlife_species_match: Counter[str] = Counter()
    wildlife_species_mismatch: Counter[str] = Counter()
    media_path_match: Counter[str] = Counter()
    media_path_mismatch: Counter[str] = Counter()
    media_index_missing: Counter[str] = Counter()
    wildlife_media_path_match: Counter[str] = Counter()
    wildlife_media_path_mismatch: Counter[str] = Counter()
    wildlife_media_index_missing: Counter[str] = Counter()
    media_path_mismatch_examples: list[dict[str, Any]] = []
    def empty_target_agreement() -> dict[str, dict[str, dict[str, Any]]]:
        return {
            split: {
                "count": {"compared": 0, "exact_matches": 0, "missing_lila_value": 0},
                **{
                    behavior: {
                        "compared": 0,
                        "within_0_005": 0,
                        "missing_lila_value": 0,
                        "absolute_error_sum": 0.0,
                    }
                    for behavior in BEHAVIORS
                },
            }
            for split in ("train", "validation")
        }

    target_agreement = empty_target_agreement()
    wildlife_target_agreement = empty_target_agreement()
    labels_by_subject_category: dict[tuple[str, str], set[tuple[Any, ...]]] = defaultdict(set)

    for annotation in data["annotations"]:
        image_id = annotation.get("image_id")
        sequence = annotation.get("seq_id")
        category = categories.get(annotation.get("category_id"))
        subject = annotation.get("subject_id")
        if image_id not in images or sequence not in sequences or category is None:
            raise ValueError(f"annotation references missing image/sequence/category in {filename}")
        image = images[image_id]
        if image["seq_id"] != sequence or image["location"] != annotation.get("location"):
            raise ValueError(f"annotation/image sequence or site mismatch in {filename}")
        if subject is None:
            raise ValueError(f"annotation missing subject_id in {filename}")
        if annotation.get("sequence_level_annotation") is not True:
            raise ValueError(f"expected sequence-level annotations in {filename}")
        split = sequences[sequence]["split"]
        split_subjects[split].add(subject)
        subjects_by_sequence[sequence].add(subject)
        sequences_by_subject[subject].add(sequence)
        categories_by_subject[subject].add(category)
        category_by_sequence[sequence].add(category)
        site = annotation["location"]
        previous_site = subject_sites.setdefault(subject, site)
        if previous_site != site:
            event_site_mismatch.add(subject)
        source_event = source_events.get(subject)
        if source_event is not None and source_event["site"] != site:
            event_site_mismatch.add(subject)
        key = (sequence, subject, annotation["category_id"])
        annotation_keys.add(key)
        label = (
            annotation.get("count"),
            *(annotation.get(name) for name in BEHAVIORS),
        )
        label_by_subject_category[key].add(label)
        labels_by_subject_category[(subject, category)].add(label)

    for sequence, labels in category_by_sequence.items():
        split = sequences[sequence]["split"]
        category_sequence_support[split].update(labels)
    for sequence, subject, category_id in annotation_keys:
        split = sequences[sequence]["split"]
        category = categories[category_id]
        values = label_by_subject_category[(sequence, subject, category_id)]
        if len(values) != 1:
            continue
        label = next(iter(values))
        if category not in {"empty", "human"}:
            count_bins[split][str(label[0])] += 1
        if category not in {"empty", "human"}:
            for behavior, value in zip(BEHAVIORS, label[1:], strict=True):
                if value is not None:
                    behavior_values[split][behavior].append(float(value))

    if split_subjects["train"] & split_subjects["validation"]:
        raise ValueError(f"subject IDs overlap train/validation in {filename}")
    if len(label_by_subject_category) != len(annotation_keys):
        raise ValueError(f"sequence annotation key cardinality mismatch in {filename}")
    inconsistent_duplicate_labels = sum(
        len(labels) > 1 for labels in label_by_subject_category.values()
    )
    unknown_subjects = set(subject_sites) - set(source_events)
    unknown_nonempty_categories = Counter(
        category
        for subject in unknown_subjects
        for category in categories_by_subject[subject]
        if category != "empty"
    )
    human_category = {key for key, value in categories.items() if value.lower() == "human"}
    human_sequences = {
        annotation["seq_id"]
        for annotation in data["annotations"]
        if annotation["category_id"] in human_category
    }
    for subject, categories_for_subject in categories_by_subject.items():
        source_event = source_events.get(subject)
        if source_event is None:
            continue
        observed_species = {
            _canonical_species(category)
            for category in categories_for_subject
            if category != "empty"
        }
        expected_species = {
            _canonical_species(species) for species in source_event["species"]
        }
        split = "train" if subject_sites[subject] in train_sites else "validation"
        if source_images is not None:
            expected_paths = source_images.get(subject)
            observed_paths = {
                path
                for sequence in sequences_by_subject[subject]
                for path in image_paths_by_sequence[sequence]
            }
            if not expected_paths:
                media_index_missing[split] += 1
                path_status = "missing"
            elif {path.casefold() for path in expected_paths} == {
                path.casefold() for path in observed_paths
            }:
                media_path_match[split] += 1
                path_status = "exact"
            else:
                media_path_mismatch[split] += 1
                path_status = "mismatch"
                if len(media_path_mismatch_examples) < 20:
                    media_path_mismatch_examples.append(
                        {
                            "subject_id": subject,
                            "source_image_paths": sorted(expected_paths),
                            "lila_file_names": sorted(observed_paths),
                        }
                    )
            if "human" not in expected_species:
                if path_status == "missing":
                    wildlife_media_index_missing[split] += 1
                elif path_status == "exact":
                    wildlife_media_path_match[split] += 1
                else:
                    wildlife_media_path_mismatch[split] += 1
        if observed_species == expected_species:
            source_species_match[split] += 1
        else:
            source_species_mismatch[split] += 1
        if "human" not in expected_species:
            if observed_species == expected_species:
                wildlife_species_match[split] += 1
            else:
                wildlife_species_mismatch[split] += 1
        if observed_species == expected_species:
            metric_scopes = [target_agreement]
            if "human" not in expected_species:
                metric_scopes.append(wildlife_target_agreement)
            for target_scope in metric_scopes:
                for species in expected_species:
                    source_target = source_event.get("species_targets", {}).get(species)
                    if source_target is None:
                        continue
                    category_name = next(
                        category
                        for category in categories_by_subject[subject]
                        if _canonical_species(category) == species
                    )
                    label_values = labels_by_subject_category[(subject, category_name)]
                    if len(label_values) != 1:
                        continue
                    lila_label = next(iter(label_values))
                    count_result = target_scope[split]["count"]
                    lila_count = lila_label[0]
                    if lila_count is None:
                        count_result["missing_lila_value"] += 1
                    else:
                        count_result["compared"] += 1
                        count_result["exact_matches"] += str(lila_count) == str(
                            source_target["count"]
                        )
                    for index, behavior in enumerate(BEHAVIORS, start=1):
                        behavior_result = target_scope[split][behavior]
                        lila_value = lila_label[index]
                        source_value = source_target["behaviors"][behavior]
                        if lila_value is None or source_value in (None, ""):
                            behavior_result["missing_lila_value"] += 1
                            continue
                        error = abs(float(lila_value) - float(source_value))
                        behavior_result["compared"] += 1
                        behavior_result["within_0_005"] += error <= 0.005
                        behavior_result["absolute_error_sum"] += error
    return {
        "season": data["info"].get("description"),
        "image_rows": len(images),
        "sequence_rows": len(sequences),
        "annotation_rows": len(data["annotations"]),
        "unique_sequence_subject_pairs": len(annotation_keys),
        "unique_subject_ids": len(subject_sites),
        "source_consensus_subject_ids": len(set(subject_sites) & set(source_events)),
        "subject_ids_not_in_consensus_metadata": len(unknown_subjects),
        "unmatched_empty_only_subject_ids": sum(
            categories_by_subject[subject] == {"empty"} for subject in unknown_subjects
        ),
        "unmatched_subject_ids_with_nonempty_category": sum(
            bool(categories_by_subject[subject] - {"empty"}) for subject in unknown_subjects
        ),
        "unmatched_nonempty_category_subject_support": dict(
            sorted(unknown_nonempty_categories.items())
        ),
        "source_event_site_mismatches": len(event_site_mismatch),
        "source_event_species_set_match": {
            split: {
                "exact_matches": source_species_match[split],
                "mismatches": source_species_mismatch[split],
                "compared": source_species_match[split] + source_species_mismatch[split],
            }
            for split in ("train", "validation")
        },
        "human_excluded_source_event_species_set_match": {
            split: {
                "exact_matches": wildlife_species_match[split],
                "mismatches": wildlife_species_mismatch[split],
                "compared": wildlife_species_match[split] + wildlife_species_mismatch[split],
            }
            for split in ("train", "validation")
        },
        "targets_on_exact_species_set_events": target_agreement,
        "targets_on_human_excluded_exact_species_set_events": wildlife_target_agreement,
        "source_event_image_path_crosswalk": (
            {
                "all_source_consensus_ids": {
                    split: {
                        "exact_path_set_matches": media_path_match[split],
                        "path_set_mismatches": media_path_mismatch[split],
                        "missing_from_source_image_index": media_index_missing[split],
                    }
                    for split in ("train", "validation")
                },
                "human_excluded": {
                    split: {
                        "exact_path_set_matches": wildlife_media_path_match[split],
                        "path_set_mismatches": wildlife_media_path_mismatch[split],
                        "missing_from_source_image_index": wildlife_media_index_missing[
                            split
                        ],
                    }
                    for split in ("train", "validation")
                },
                "path_mismatch_examples": media_path_mismatch_examples,
            }
            if source_images is not None
            else None
        ),
        "split": {
            split: {
                "sites": len({row["site"] for row in sequences.values() if row["split"] == split}),
                "sequences": sum(row["split"] == split for row in sequences.values()),
                "images": sum(
                    image["location"] in (train_sites if split == "train" else validation_sites)
                    for image in images.values()
                ),
                "subjects": len(split_subjects[split]),
                "subject_category_annotation_pairs": sum(
                    sequences[sequence]["split"] == split for sequence, _, _ in annotation_keys
                ),
                "unique_sequence_category_support": dict(
                    sorted(category_sequence_support[split].items())
                ),
                "count_bins": dict(sorted(count_bins[split].items())),
                "behavior_mean_fractions": {
                    name: sum(values) / len(values) if values else None
                    for name, values in behavior_values[split].items()
                },
                "behavior_annotation_value_counts": {
                    name: len(values) for name, values in behavior_values[split].items()
                },
                "behavior_values_outside_unit_interval": sum(
                    not 0 <= value <= 1
                    for values in behavior_values[split].values()
                    for value in values
                ),
            }
            for split in ("train", "validation")
        },
        "human_labeled_sequences_in_metadata": len(human_sequences),
        "human_labeled_sequences_with_image_index_row": sum(
            bool(image_ids_by_sequence[sequence]) for sequence in human_sequences
        ),
        "sequences_with_multiple_subject_ids": sum(
            len(subjects) > 1 for subjects in subjects_by_sequence.values()
        ),
        "duplicate_subject_category_labels_with_conflicting_values": inconsistent_duplicate_labels,
        "_subject_splits": {
            subject: "train" if site in train_sites else "validation"
            for subject, site in subject_sites.items()
        },
        "category_names": sorted(set(categories.values())),
    }


def run_audit(
    metadata_directory: Path,
    download_manifest_path: Path,
    split_path: Path,
    consensus_path: Path,
    all_images_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    train_sites, validation_sites = read_split(split_path)
    source_events = read_consensus(consensus_path)
    source_images = read_image_index(all_images_path)
    download_manifest = json.loads(download_manifest_path.read_text(encoding="utf-8"))
    manifest_files = {item["name"]: item for item in download_manifest["files"]}
    if set(manifest_files) != set(SEASONS):
        raise ValueError("download manifest does not cover exactly seasons 1-6")
    seasons: dict[str, Any] = {}
    global_subject_splits: dict[str, str] = {}
    cross_season_subject_overlap: Counter[str] = Counter()
    for filename in SEASONS:
        path = metadata_directory / filename
        expected = manifest_files[filename]
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"LILA archive byte count mismatch: {filename}")
        if file_hash(path, "sha256") != expected["sha256"]:
            raise ValueError(f"LILA archive SHA-256 mismatch: {filename}")
        data = _load_season(path)
        report = _audit_season(
            data, filename, train_sites, validation_sites, source_events, source_images
        )
        season_subject_splits = report.pop("_subject_splits")
        for subject, split in season_subject_splits.items():
            if subject in global_subject_splits:
                previous = global_subject_splits[subject]
                if previous != split:
                    raise ValueError(
                        f"subject ID crosses train/validation across seasons: {subject}"
                    )
                cross_season_subject_overlap[subject] += 1
            else:
                global_subject_splits[subject] = split
        seasons[filename] = report
        del data
        gc.collect()
    report = {
        "status": "PINNED_LILA_COCO_METADATA_AUDIT_MEDIA_NOT_DOWNLOADED",
        "source": {
            "dataset": "Snapshot Serengeti seasons 1-6 LILA COCO Camera Traps metadata",
            "revision": "LILA v2.0; official per-season metadata archives",
            "metadata_image_release_license": "CDLA-Permissive variant per LILA dataset page",
            "human_image_release_policy": (
                "LILA states human-class images are removed for privacy; labels remain in metadata"
            ),
            "site_split_sha256": file_hash(split_path, "sha256"),
            "consensus_md5": file_hash(consensus_path, "md5"),
            "all_images_sha256": file_hash(all_images_path, "sha256"),
            "download_manifest_sha256": file_hash(download_manifest_path, "sha256"),
            "archive_files": download_manifest["files"],
        },
        "split": {
            "train_sites": len(train_sites),
            "validation_sites": len(validation_sites),
            "site_overlap": len(train_sites & validation_sites),
            "all_sequence_images_grouped_by_site": True,
            "train_validation_subject_overlap": 0,
            "subject_ids_present_in_multiple_season_archives": sum(
                count > 1 for count in cross_season_subject_overlap.values()
            ),
            "source_consensus_events_not_found_in_lila_metadata": len(
                set(source_events) - set(global_subject_splits)
            ),
            "source_consensus_missing_from_lila_by_split": {
                split: sum(
                    subject not in global_subject_splits
                    and ("train" if event["site"] in train_sites else "validation") == split
                    for subject, event in source_events.items()
                )
                for split in ("train", "validation")
            },
            "source_consensus_missing_from_lila_species_support": dict(
                sorted(
                    Counter(
                        species
                        for subject in set(source_events) - set(global_subject_splits)
                        for species in source_events[subject]["species"]
                    ).items()
                )
            ),
            "lila_nonempty_subject_ids_not_in_dryad_consensus": sum(
                season["unmatched_subject_ids_with_nonempty_category"]
                for season in seasons.values()
            ),
            "source_consensus_unique_events": len(source_events),
            "lila_unique_subject_ids": len(global_subject_splits),
        },
        "seasons": seasons,
        "media_downloaded": False,
        "model_loaded": False,
        "gpu_used": False,
        "fit_admitted": False,
        "limits": [
            (
                "COCO annotations are sequence-level; image rows within a sequence "
                "are not independent examples."
            ),
            (
                "LILA metadata can retain human labels while privacy-removed image objects "
                "are unavailable; object-level absence requires a separate sampled HEAD check."
            ),
            "No image bytes or image-content duplicates were examined.",
            (
                "The validation split and expert labels are public development data, "
                "not a blind audit."
            ),
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-directory", type=Path, required=True)
    parser.add_argument("--download-manifest", type=Path, required=True)
    parser.add_argument("--site-split", type=Path, required=True)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--all-images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(
        args.metadata_directory,
        args.download_manifest,
        args.site_split,
        args.consensus,
        args.all_images,
        args.output,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
