"""Measure a deterministic site-held-out development split within train sites."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.analyze_snapshot_serengeti_train_support import (
    _read_lila_train_metadata,
    _read_source_paths,
    _read_train_events,
)


def rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def split_sites(
    train_sites: set[str], *, seed: int = 17, development_site_count: int = 36
) -> tuple[set[str], set[str]]:
    if not train_sites or not 0 < development_site_count < len(train_sites):
        raise ValueError("development site count must be positive and below train size")
    ordered = sorted(train_sites, key=lambda site: rank(seed, f"site:{site}"))
    development = set(ordered[:development_site_count])
    fit = train_sites - development
    if fit & development or fit | development != train_sites:
        raise ValueError("internal train/development site split is invalid")
    return fit, development


def _sha_ids(values: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def audit(
    consensus: Path,
    all_images: Path,
    site_split: Path,
    metadata_directory: Path,
    download_manifest: Path,
    *,
    seed: int = 17,
    development_site_count: int = 36,
    top_species_count: int = 8,
) -> dict[str, Any]:
    events, _, site_roles = _read_train_events(consensus, site_split)
    train_sites = {site for site, role in site_roles.items() if role == "train"}
    fit_sites, development_sites = split_sites(
        train_sites, seed=seed, development_site_count=development_site_count
    )
    source_paths = _read_source_paths(all_images, set(events))
    (
        lila_species,
        _lila_counts,
        lila_paths,
        _lila_frames,
        _lila_sequences,
    ) = _read_lila_train_metadata(
        metadata_directory, download_manifest, train_sites, set(events)
    )

    fit_species: Counter[str] = Counter()
    development_species: Counter[str] = Counter()
    fit_group_support: dict[str, set[str]] = defaultdict(set)
    development_group_support: dict[str, set[str]] = defaultdict(set)
    fit_image_counts: Counter[str] = Counter()
    development_image_counts: Counter[str] = Counter()
    fit_event_ids: set[str] = set()
    development_event_ids: set[str] = set()
    excluded_human_events = 0
    excluded_path_mismatch = 0
    excluded_species_mismatch = 0

    for event_id, event in events.items():
        if "human" in event["species"]:
            excluded_human_events += 1
            continue
        source = {path.casefold() for path in source_paths.get(event_id, set())}
        media = {path.casefold() for path in lila_paths.get(event_id, set())}
        if not source or source != media:
            excluded_path_mismatch += 1
            continue
        if lila_species.get(event_id, set()) != event["species"]:
            excluded_species_mismatch += 1
            continue
        site = event["site"]
        if site not in fit_sites | development_sites:
            raise ValueError(f"eligible event is outside internal train sites: {event_id}")
        is_development = site in development_sites
        ids = development_event_ids if is_development else fit_event_ids
        counts = development_species if is_development else fit_species
        groups = development_group_support if is_development else fit_group_support
        image_counts = development_image_counts if is_development else fit_image_counts
        ids.add(event_id)
        for species in event["species"]:
            counts[species] += 1
            groups[species].add(site)
            image_counts[species] += len(lila_paths[event_id])

    selected_species = sorted(
        fit_species, key=lambda species: (-fit_species[species], species)
    )[:top_species_count]
    support = {
        species: {
            "fit_positive_events": fit_species[species],
            "fit_sites": len(fit_group_support[species]),
            "development_positive_events": development_species[species],
            "development_sites": len(development_group_support[species]),
            "fit_images": fit_image_counts[species],
            "development_images": development_image_counts[species],
        }
        for species in selected_species
    }
    if fit_event_ids & development_event_ids:
        raise ValueError("event identity overlaps internal site split")
    return {
        "schema_version": 1,
        "audit_id": "snapshot-serengeti-internal-site-split-20261206",
        "status": "TRAIN_ONLY_SITE_SPLIT_SUPPORT_AUDIT",
        "seed": seed,
        "official_train_sites": len(train_sites),
        "fit_sites": len(fit_sites),
        "development_sites": len(development_sites),
        "fit_events": len(fit_event_ids),
        "development_events": len(development_event_ids),
        "fit_event_ids_sha256": _sha_ids(fit_event_ids),
        "development_event_ids_sha256": _sha_ids(development_event_ids),
        "fit_site_ids_sha256": _sha_ids(fit_sites),
        "development_site_ids_sha256": _sha_ids(development_sites),
        "excluded_human_events": excluded_human_events,
        "excluded_path_mismatch_events": excluded_path_mismatch,
        "excluded_species_mismatch_events": excluded_species_mismatch,
        "top_species_selected_from_fit_only": support,
        "validation_or_sealed_audit_used": False,
        "media_bytes_read": False,
        "model_loaded": False,
        "gpu_used": False,
        "source_hashes": {
            "consensus_md5": hashlib.md5(consensus.read_bytes()).hexdigest(),
            "all_images_sha256": hashlib.sha256(all_images.read_bytes()).hexdigest(),
            "site_split_sha256": hashlib.sha256(site_split.read_bytes()).hexdigest(),
            "download_manifest_sha256": hashlib.sha256(
                download_manifest.read_bytes()
            ).hexdigest(),
        },
        "limitations": [
            (
                "Internal development sites are a deterministic holdout of "
                "publisher-train sites, not a blind or sealed test."
            ),
            "Species class selection uses fit-site support only.",
            "Media availability was verified only on a separate 16-event sample.",
            "DINOv2 LVD-142M exact/near overlap with these images is unknown.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--all-images", type=Path, required=True)
    parser.add_argument("--site-split", type=Path, required=True)
    parser.add_argument("--metadata-directory", type=Path, required=True)
    parser.add_argument("--download-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--development-site-count", type=int, default=36)
    parser.add_argument("--top-species-count", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite split audit: {args.output}")
    result = audit(
        args.consensus,
        args.all_images,
        args.site_split,
        args.metadata_directory,
        args.download_manifest,
        seed=args.seed,
        development_site_count=args.development_site_count,
        top_species_count=args.top_species_count,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        key: value for key, value in result.items() if not key.endswith("sha256")
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
