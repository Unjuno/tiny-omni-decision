"""Probe a deterministic, site-stratified train-only Snapshot Serengeti media sample.

The script retains media bytes in memory only. It verifies source metadata,
crosswalks, privacy filtering, TLS source host, JPEG decoding, and media hashes.
It never reads publisher-validation records or loads a model.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from scripts.pretrained_reuse.audit_snapshot_serengeti_lila_index import (
    EXPECTED_ALL_IMAGES_SHA256,
    EXPECTED_CONSENSUS_MD5,
    EXPECTED_SPLIT_SHA256,
    SEASONS,
    _canonical_species,
    file_hash,
    read_split,
)

IMAGE_BASE_URL = "https://lilawildlife.blob.core.windows.net/lila-wildlife/snapshotserengeti-unzipped/"
IMAGE_HOST = "lilawildlife.blob.core.windows.net"
DEFAULT_SEED = 17017


def _load_season(path: Path, expected_sha256: str) -> dict[str, Any]:
    if file_hash(path, "sha256") != expected_sha256:
        raise ValueError(f"LILA archive SHA-256 mismatch: {path.name}")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != 1 or Path(names[0]).name != names[0] or not names[0].endswith(".json"):
            raise ValueError(f"unexpected LILA archive contents: {path.name}")
        with archive.open(names[0]) as stream:
            data = json.load(stream)
    if not {"images", "annotations", "categories", "info"}.issubset(data):
        raise ValueError(f"incomplete COCO metadata: {path.name}")
    if data["info"].get("version") != "2.0":
        raise ValueError(f"unexpected LILA metadata version: {path.name}")
    return data


def build_eligible_events(
    data: dict[str, Any],
    source_events: dict[str, dict[str, Any]],
    source_images: dict[str, set[str]],
    train_sites: set[str],
) -> list[dict[str, Any]]:
    categories = {item["id"]: item["name"] for item in data["categories"]}
    sequence_paths: dict[str, set[str]] = defaultdict(set)
    sequence_sites: dict[str, str] = {}
    train_image_ids: set[Any] = set()
    for image in data["images"]:
        sequence = image.get("seq_id")
        site = image.get("location")
        path = str(image.get("file_name", "")).replace("\\", "/")
        if not sequence or not site or not path:
            raise ValueError("LILA image is missing sequence, site, or path")
        if site not in train_sites:
            continue
        train_image_ids.add(image["id"])
        previous_site = sequence_sites.setdefault(sequence, site)
        if previous_site != site:
            raise ValueError(f"LILA sequence crosses sites: {sequence}")
        sequence_paths[sequence].add(path)

    sequences_by_subject: dict[str, set[str]] = defaultdict(set)
    species_by_subject: dict[str, set[str]] = defaultdict(set)
    sites_by_subject: dict[str, set[str]] = defaultdict(set)
    for annotation in data["annotations"]:
        image_id = annotation.get("image_id")
        sequence = annotation.get("seq_id")
        subject = annotation.get("subject_id")
        category = categories.get(annotation.get("category_id"))
        if not image_id or not sequence or not subject or category is None:
            raise ValueError("LILA annotation is missing image, sequence, subject, or category")
        if annotation.get("location") not in train_sites:
            continue
        if image_id not in train_image_ids:
            raise ValueError(f"train annotation references missing train image: {image_id}")
        if sequence not in sequence_paths:
            raise ValueError(f"LILA annotation references missing sequence: {sequence}")
        sequences_by_subject[subject].add(sequence)
        species_by_subject[subject].add(_canonical_species(category))
        sites_by_subject[subject].add(str(annotation.get("location", "")))

    eligible: list[dict[str, Any]] = []
    for subject, observed_species in species_by_subject.items():
        source = source_events.get(subject)
        if source is None:
            continue
        sites = sites_by_subject[subject]
        if len(sites) != 1:
            raise ValueError(f"source event maps to multiple LILA sites: {subject}")
        site = next(iter(sites))
        if site not in train_sites:
            continue
        expected_species = {_canonical_species(value) for value in source["species"]}
        if "human" in expected_species or expected_species != observed_species:
            continue
        expected_paths = {value.replace("\\", "/") for value in source_images.get(subject, set())}
        actual_paths = {
            path
            for sequence in sequences_by_subject[subject]
            for path in sequence_paths[sequence]
        }
        if not expected_paths or expected_paths != actual_paths:
            continue
        sequences = sorted(sequences_by_subject[subject])
        eligible.append(
            {
                "event_id": subject,
                "site_id": site,
                "sequence_ids": sequences,
                "image_paths": sorted(actual_paths),
                "species": sorted(source["species"]),
                "path_count": len(actual_paths),
            }
        )
    return eligible


def select_site_stratified_sample(
    candidates: list[dict[str, Any]], *, sample_size: int, seed: int
) -> list[dict[str, Any]]:
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in candidates:
        by_site[record["site_id"]].append(record)
    if sample_size > len(candidates):
        raise ValueError("sample_size exceeds eligible train event count")
    for site, records in by_site.items():
        records.sort(key=lambda row: _rank(seed, f"event:{site}:{row['event_id']}"))
    sites = sorted(by_site, key=lambda site: _rank(seed, f"site:{site}"))
    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < sample_size:
        for site in sites:
            records = by_site[site]
            if depth < len(records):
                selected.append(records[depth])
                if len(selected) == sample_size:
                    break
        depth += 1
    return selected


def _rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def image_url(relative_path: str) -> str:
    if not relative_path or relative_path.startswith(("/", "\\")):
        raise ValueError("image path must be relative")
    parts = relative_path.replace("\\", "/").split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("image path has unsafe path components")
    return IMAGE_BASE_URL + urllib.parse.quote("/".join(parts), safe="/")


def inspect_media(data: bytes, *, content_type: str) -> dict[str, Any]:
    if content_type.split(";", 1)[0].strip().lower() not in {"image/jpeg", "image/jpg"}:
        raise ValueError(f"unexpected content type: {content_type}")
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        with Image.open(BytesIO(data)) as image:
            if image.format != "JPEG":
                raise ValueError(f"decoded format is not JPEG: {image.format}")
            width, height = image.size
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("image bytes are not a decodable JPEG") from exc
    if width <= 0 or height <= 0:
        raise ValueError("invalid image dimensions")
    return {
        "bytes": len(data),
        "width": width,
        "height": height,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def fetch_image(
    relative_path: str, *, timeout_seconds: float, max_bytes: int
) -> dict[str, Any]:
    url = image_url(relative_path)
    request = urllib.request.Request(url, headers={"User-Agent": "tiny-omni-decision-data-audit/1"})
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        if response.status != 200:
            raise ValueError(f"unexpected HTTP status {response.status}")
        final_url = urllib.parse.urlparse(response.geturl())
        if final_url.scheme != "https" or final_url.hostname != IMAGE_HOST:
            raise ValueError("media redirect left the pinned HTTPS host")
        content_type = response.headers.get("Content-Type", "")
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > max_bytes:
            raise ValueError(f"image exceeds byte limit: {relative_path}")
        payload = response.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise ValueError(f"image exceeds byte limit: {relative_path}")
    result = inspect_media(payload, content_type=content_type)
    result.update(
        {
            "http_status": 200,
            "content_type": content_type,
            "content_length": int(content_length) if content_length else None,
        }
    )
    if result["content_length"] is not None and result["content_length"] != result["bytes"]:
        raise ValueError(f"Content-Length mismatch for {relative_path}")
    return result


def run_sample(
    metadata_directory: Path,
    download_manifest_path: Path,
    split_path: Path,
    consensus_path: Path,
    all_images_path: Path,
    output_directory: Path,
    *,
    sample_size: int = 128,
    seed: int = DEFAULT_SEED,
    timeout_seconds: float = 20.0,
    max_total_bytes: int = 536_870_912,
    max_image_bytes: int = 16_777_216,
) -> dict[str, Any]:
    if output_directory.exists():
        raise FileExistsError(f"refusing to overwrite sample output: {output_directory}")
    if file_hash(split_path, "sha256") != EXPECTED_SPLIT_SHA256:
        raise ValueError("publisher site split SHA-256 mismatch")
    if file_hash(consensus_path, "md5") != EXPECTED_CONSENSUS_MD5:
        raise ValueError("pinned consensus metadata MD5 mismatch")
    if file_hash(all_images_path, "sha256") != EXPECTED_ALL_IMAGES_SHA256:
        raise ValueError("pinned all_images.csv SHA-256 mismatch")
    train_sites, validation_sites = read_split(split_path)
    if train_sites & validation_sites:
        raise ValueError("train/validation sites overlap")
    source_events: dict[str, dict[str, Any]] = {}
    with consensus_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["SiteID"] not in train_sites:
                continue
            event = row["CaptureEventID"]
            entry = source_events.setdefault(
                event, {"site": row["SiteID"], "species": set()}
            )
            if entry["site"] != row["SiteID"]:
                raise ValueError(f"source event maps to multiple train sites: {event}")
            entry["species"].add(row["Species"])
    source_images: dict[str, set[str]] = defaultdict(set)
    with all_images_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            event = row["CaptureEventID"]
            if event not in source_events:
                continue
            image_path = row["URL_Info"].replace("\\", "/")
            if not image_path:
                raise ValueError(f"train image row missing URL_Info: {event}")
            source_images[event].add(image_path)
    download_manifest = json.loads(download_manifest_path.read_text(encoding="utf-8"))
    manifest_files = {item["name"]: item for item in download_manifest["files"]}
    if set(manifest_files) != set(SEASONS):
        raise ValueError("download manifest does not cover exactly seasons 1-6")

    eligible: list[dict[str, Any]] = []
    for filename in SEASONS:
        archive_path = metadata_directory / filename
        expected = manifest_files[filename]
        if archive_path.stat().st_size != expected["bytes"]:
            raise ValueError(f"LILA archive size mismatch: {filename}")
        data = _load_season(archive_path, expected["sha256"])
        eligible.extend(build_eligible_events(data, source_events, source_images, train_sites))
        del data
        gc.collect()
    by_id = {record["event_id"]: record for record in eligible}
    if len(by_id) != len(eligible):
        raise ValueError("source event appears in multiple LILA seasons")
    selected = select_site_stratified_sample(eligible, sample_size=sample_size, seed=seed)
    unique_paths = sorted({path for record in selected for path in record["image_paths"]})
    inspected = []
    total_bytes = 0
    for path in unique_paths:
        remaining_bytes = max_total_bytes - total_bytes
        if remaining_bytes <= 0:
            raise ValueError("sample reached total download byte limit")
        result = fetch_image(
            path,
            timeout_seconds=timeout_seconds,
            max_bytes=min(max_image_bytes, remaining_bytes),
        )
        total_bytes += result["bytes"]
        inspected.append({"path": path, **result})
    manifest = {
        "schema_version": 1,
        "audit_id": "snapshot-serengeti-train-media-sample-v2-20261206",
        "dataset": "Snapshot Serengeti LILA v2.0 seasons 1-6; exact Dryad crosswalk train subset",
        "source_revision": "LILA COCO Camera Traps v2.0; official seasons 1-6",
        "seed": seed,
        "selection": (
            "deterministic site-stratified sample from exact species/path matches, "
            "human-excluded official-train events only"
        ),
        "publisher_validation_records_present_in_metadata": True,
        "publisher_validation_labels_used_for_selection": False,
        "publisher_validation_ids_used_for_selection": False,
        "sealed_audit_read": False,
        "model_loaded": False,
        "gpu_used": False,
        "media_saved": False,
        "fit_admitted": False,
        "source_hashes": {
            "site_split_sha256": file_hash(split_path, "sha256"),
            "consensus_md5": file_hash(consensus_path, "md5"),
            "all_images_sha256": file_hash(all_images_path, "sha256"),
            "download_manifest_sha256": file_hash(download_manifest_path, "sha256"),
            "lila_archives_sha256": {name: manifest_files[name]["sha256"] for name in SEASONS},
        },
        "eligible_event_count": len(eligible),
        "eligible_site_count": len({record["site_id"] for record in eligible}),
        "selected_event_count": len(selected),
        "selected_site_count": len({record["site_id"] for record in selected}),
        "selected_events": selected,
        "unique_image_count": len(inspected),
        "verified_images": inspected,
        "total_bytes_retrieved": sum(item["bytes"] for item in inspected),
        "all_images_decoded": True,
    }
    output_directory.mkdir(parents=True, exist_ok=False)
    output_path = output_directory / "media-sample-manifest.json"
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-directory", type=Path, required=True)
    parser.add_argument("--download-manifest", type=Path, required=True)
    parser.add_argument("--site-split", type=Path, required=True)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--all-images", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    parser.add_argument("--max-total-bytes", type=int, default=536_870_912)
    parser.add_argument("--max-image-bytes", type=int, default=16_777_216)
    args = parser.parse_args()
    result = run_sample(
        args.metadata_directory,
        args.download_manifest,
        args.site_split,
        args.consensus,
        args.all_images,
        args.output_directory,
        sample_size=args.sample_size,
        seed=args.seed,
        timeout_seconds=args.timeout_seconds,
        max_total_bytes=args.max_total_bytes,
        max_image_bytes=args.max_image_bytes,
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in {"selected_events", "verified_images"}
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
