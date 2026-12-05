"""Count source-group and target support after the pinned Serengeti train masks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CONSENSUS_MD5 = "5ed2d32fd09127c178cf9dca8ccfd623"
ALL_IMAGES_SHA256 = "e6e130b76060d19f90fb28ef12ec81fb5a652ac894fa77f5142b2711455558ba"
SITE_SPLIT_SHA256 = "769281406407271a9f359c2d48013eb357c88d784f1533beb5ce85f7fcb20d7e"
COUNT_BINS = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11-50", "51+")
SEASONS = tuple(f"SnapshotSerengetiS{season:02d}.json.zip" for season in range(1, 7))


def _digest(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _canonical_species(name: str) -> str:
    normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
    return {"monkeyvervet": "vervetmonkey"}.get(normalized, normalized)


def _read_train_events(
    consensus_csv: Path, site_split_json: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]], dict[str, str]]:
    if _digest(consensus_csv, "md5") != CONSENSUS_MD5:
        raise ValueError("pinned consensus_data.csv MD5 mismatch")
    split_bytes = site_split_json.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != SITE_SPLIT_SHA256:
        raise ValueError("publisher site split SHA-256 mismatch")
    split_document = json.loads(split_bytes)
    train_sites = set(split_document["splits"]["train"])
    validation_sites = set(split_document["splits"]["val"])
    if not train_sites or not validation_sites or train_sites & validation_sites:
        raise ValueError("publisher site split is empty or overlapping")

    events: dict[str, dict[str, Any]] = {}
    with consensus_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            site = row["SiteID"].strip()
            if site not in train_sites:
                continue
            event_id = row["CaptureEventID"].strip()
            species = _canonical_species(row["Species"].strip())
            count_bin = row["Count"].strip()
            if not event_id or not species or count_bin not in COUNT_BINS:
                raise ValueError("train consensus contains an invalid event/species/count")
            try:
                int(row["NumImages"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid image count for train event {event_id}") from exc
            event = events.setdefault(
                event_id,
                {"site": site, "species": set(), "counts": {}, "num_images": int(row["NumImages"])},
            )
            if event["site"] != site or event["num_images"] != int(row["NumImages"]):
                raise ValueError(f"train event identity conflict: {event_id}")
            if species in event["species"]:
                raise ValueError(f"duplicate train event/species row: {event_id}/{species}")
            event["species"].add(species)
            event["counts"][species] = count_bin

    return events, {}, {site: "train" for site in train_sites}


def _read_source_paths(all_images_csv: Path, train_event_ids: set[str]) -> dict[str, set[str]]:
    if _digest(all_images_csv, "sha256") != ALL_IMAGES_SHA256:
        raise ValueError("pinned all_images.csv SHA-256 mismatch")
    paths: dict[str, set[str]] = defaultdict(set)
    with all_images_csv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"CaptureEventID", "URL_Info"}.issubset(reader.fieldnames or []):
            raise ValueError("all_images.csv is missing required columns")
        for row in reader:
            event_id = row["CaptureEventID"].strip()
            if event_id not in train_event_ids:
                continue
            image_path = row["URL_Info"].replace("\\", "/").strip()
            if not image_path:
                raise ValueError(f"empty source image path for {event_id}")
            paths[event_id].add(image_path)
    return dict(paths)


def _read_lila_train_metadata(
    metadata_directory: Path,
    download_manifest_json: Path,
    train_sites: set[str],
    train_event_ids: set[str],
) -> tuple[
    dict[str, set[str]],
    dict[str, dict[str, str]],
    dict[str, set[str]],
    dict[str, set[tuple[str, int]]],
    dict[str, set[str]],
]:
    receipt = json.loads(download_manifest_json.read_text(encoding="utf-8"))
    file_receipts = {entry["name"]: entry for entry in receipt["files"]}
    if set(file_receipts) != set(SEASONS):
        raise ValueError("LILA archive receipt does not contain exactly six pinned seasons")

    lila_species: dict[str, set[str]] = defaultdict(set)
    lila_counts: dict[str, dict[str, str]] = defaultdict(dict)
    lila_paths: dict[str, set[str]] = defaultdict(set)
    lila_frames: dict[str, set[tuple[str, int]]] = defaultdict(set)
    lila_sequence_ids: dict[str, set[str]] = defaultdict(set)

    for filename in SEASONS:
        path = metadata_directory / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        info = file_receipts[filename]
        if path.stat().st_size != info["bytes"] or _digest(path, "sha256") != info["sha256"]:
            raise ValueError(f"pinned LILA archive hash/size mismatch: {filename}")
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != 1 or not names[0].endswith(".json"):
                raise ValueError(f"unexpected COCO archive layout: {filename}")
            with archive.open(names[0]) as source:
                document = json.load(source)
        if document.get("info", {}).get("version") != "2.0":
            raise ValueError(f"unexpected LILA metadata version: {filename}")

        sequence_subject: dict[str, str] = {}
        for annotation in document["annotations"]:
            site = annotation.get("location")
            event_id = annotation.get("subject_id")
            sequence_id = annotation.get("seq_id")
            if site not in train_sites or event_id not in train_event_ids:
                continue
            if not sequence_id:
                raise ValueError(f"annotation missing seq_id in {filename}")
            previous = sequence_subject.setdefault(sequence_id, event_id)
            if previous != event_id:
                raise ValueError(f"LILA sequence maps to multiple train events: {sequence_id}")
        categories = {
            str(item["id"]): _canonical_species(item["name"])
            for item in document["categories"]
        }
        sequence_label_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for annotation in document["annotations"]:
            site = annotation.get("location")
            event_id = annotation.get("subject_id")
            sequence_id = annotation.get("seq_id")
            if site not in train_sites or event_id not in train_event_ids:
                continue
            sequence_label_rows[sequence_id].append(annotation)
        for sequence_id, sequence_annotations in sequence_label_rows.items():
            event_id = sequence_subject[sequence_id]
            lila_sequence_ids[event_id].add(sequence_id)
            for annotation in sequence_annotations:
                species = categories[str(annotation["category_id"])]
                lila_species[event_id].add(species)
                count = str(annotation.get("count", "")).strip()
                prior = lila_counts[event_id].setdefault(species, count)
                if prior != count:
                    raise ValueError(f"conflicting LILA count labels: {event_id}/{species}")

        for image in document["images"]:
            sequence_id = image.get("seq_id")
            if sequence_id not in sequence_subject:
                continue
            event_id = sequence_subject[sequence_id]
            file_name = str(image.get("file_name", "")).replace("\\", "/").strip()
            if not file_name:
                raise ValueError(f"train LILA image missing file_name: {sequence_id}")
            try:
                frame_num = int(image["frame_num"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"train LILA image has invalid frame_num: {sequence_id}") from exc
            lila_paths[event_id].add(file_name)
            lila_frames[event_id].add((file_name, frame_num))

    return (
        dict(lila_species),
        dict(lila_counts),
        dict(lila_paths),
        dict(lila_frames),
        dict(lila_sequence_ids),
    )


def _summarize_train_events(
    events: dict[str, dict[str, Any]],
    source_paths: dict[str, set[str]],
    lila_species: dict[str, set[str]],
    lila_counts: dict[str, dict[str, str]],
    lila_paths: dict[str, set[str]],
    lila_frames: dict[str, set[tuple[str, int]]],
    lila_sequence_ids: dict[str, set[str]],
) -> dict[str, Any]:
    counts = Counter()
    eligible_events: dict[str, dict[str, Any]] = {}
    for event_id, event in events.items():
        counts["train_consensus_events"] += 1
        if "human" in event["species"]:
            counts["excluded_human_events"] += 1
            continue
        counts["wildlife_events"] += 1
        if {path.casefold() for path in source_paths.get(event_id, set())} != {
            path.casefold() for path in lila_paths.get(event_id, set())
        }:
            counts["excluded_nonexact_path_set"] += 1
            continue
        if lila_species.get(event_id, set()) != event["species"]:
            counts["excluded_nonexact_species_set"] += 1
            continue
        counts["eligible_exact_path_and_species_events"] += 1
        species_rows = {}
        for species, source_count in event["counts"].items():
            lila_count = lila_counts.get(event_id, {}).get(species, "")
            agrees = source_count == lila_count
            counts["species_event_rows"] += 1
            counts["count_file_agreement_rows" if agrees else "count_file_disagreement_rows"] += 1
            species_rows[species] = {"count_bin": source_count, "lila_count_agrees": agrees}
        eligible_events[event_id] = {
            "site": event["site"],
            "species": species_rows,
            "distinct_images": len(lila_paths[event_id]),
            "distinct_frame_records": len(lila_frames.get(event_id, set())),
            "sequence_ids": len(lila_sequence_ids.get(event_id, set())),
        }

    species_support: dict[str, dict[str, Any]] = {}
    species_count_support: dict[str, dict[str, Any]] = {}
    frame_dist: Counter[str] = Counter()
    distinct_frame_dist: Counter[str] = Counter()
    for event in eligible_events.values():
        image_count = event["distinct_images"]
        frame_dist["1" if image_count == 1 else "2" if image_count == 2 else "3+"] += 1
        frame_records = event["distinct_frame_records"]
        frame_bucket = "1" if frame_records == 1 else "2" if frame_records == 2 else "3+"
        distinct_frame_dist[frame_bucket] += 1
        for species, label in event["species"].items():
            support = species_support.setdefault(
                species, {"species_events": 0, "sites": set()}
            )
            support["species_events"] += 1
            support["sites"].add(event["site"])
            key = f"{species}|{label['count_bin']}"
            bin_support = species_count_support.setdefault(
                key,
                {
                    "species": species,
                    "count_bin": label["count_bin"],
                    "species_events": 0,
                    "sites": set(),
                    "lila_count_agrees": 0,
                },
            )
            bin_support["species_events"] += 1
            bin_support["sites"].add(event["site"])
            bin_support["lila_count_agrees"] += int(label["lila_count_agrees"])

    def finalize(values: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        output = {}
        for key, value in values.items():
            finalized = dict(value)
            finalized["sites"] = len(value["sites"])
            if "lila_count_agrees" in value:
                finalized["lila_count_agreement_rate"] = (
                    value["lila_count_agrees"] / value["species_events"]
                    if value["species_events"]
                    else None
                )
            output[key] = finalized
        return dict(sorted(output.items()))

    return {
        "status": "TRAIN_ONLY_METADATA_SUPPORT_SCREEN",
        "counts": dict(sorted(counts.items())),
        "eligible_train_sites": len({event["site"] for event in eligible_events.values()}),
        "eligible_train_events": len(eligible_events),
        "independent_train_group_unit": "publisher camera site",
        "species_support": finalize(species_support),
        "species_count_bin_support": finalize(species_count_support),
        "distinct_image_count_per_event": dict(sorted(frame_dist.items())),
        "distinct_file_frame_records_per_event": dict(sorted(distinct_frame_dist.items())),
        "validation_labels_used": False,
        "media_bytes_read": False,
    }


def analyze(
    consensus_csv: Path,
    all_images_csv: Path,
    site_split_json: Path,
    metadata_directory: Path,
    download_manifest_json: Path,
) -> dict[str, Any]:
    events, _, site_roles = _read_train_events(consensus_csv, site_split_json)
    train_sites = {site for site, role in site_roles.items() if role == "train"}
    source_paths = _read_source_paths(all_images_csv, set(events))
    (
        lila_species,
        lila_counts,
        lila_paths,
        lila_frames,
        lila_sequence_ids,
    ) = _read_lila_train_metadata(
        metadata_directory, download_manifest_json, train_sites, set(events)
    )
    result = _summarize_train_events(
        events, source_paths, lila_species, lila_counts, lila_paths, lila_frames, lila_sequence_ids
    )
    result["inputs"] = {
        "consensus_md5": _digest(consensus_csv, "md5"),
        "all_images_sha256": _digest(all_images_csv, "sha256"),
        "site_split_sha256": _digest(site_split_json, "sha256"),
        "lila_download_manifest_sha256": _digest(download_manifest_json, "sha256"),
    }
    result["caveats"] = [
        "Dryad/LILA count agreement is cross-file consistency, not independent ground truth",
        "camera sites are independent groups; events within a site are not independent",
        "frame counts are metadata counts, not evidence of temporal or pixel diversity",
        "published validation and expert labels were read in earlier project work",
        "archives were parsed; validation labels were excluded from aggregation",
    ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--all-images", type=Path, required=True)
    parser.add_argument("--site-split", type=Path, required=True)
    parser.add_argument("--metadata-directory", type=Path, required=True)
    parser.add_argument("--download-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {args.output}")
    result = analyze(
        args.consensus,
        args.all_images,
        args.site_split,
        args.metadata_directory,
        args.download_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": result["status"]}))


if __name__ == "__main__":
    main()
