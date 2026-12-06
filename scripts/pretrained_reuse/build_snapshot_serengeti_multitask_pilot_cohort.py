"""Build a balanced, site-disjoint Snapshot Serengeti image-question cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.analyze_snapshot_serengeti_train_support import (
    COUNT_BINS,
    _read_lila_train_metadata,
    _read_source_paths,
    _read_train_events,
)
from scripts.pretrained_reuse.audit_snapshot_serengeti_internal_site_split import (
    split_sites,
)


def rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_balanced_event_ids(
    events: dict[str, dict[str, Any]],
    *,
    species: str,
    positive: bool,
    sample_size: int,
    seed: int,
    split: str,
    count_agreement: dict[str, bool] | None = None,
) -> list[str]:
    if sample_size <= 0:
        raise ValueError("sample size must be positive")
    candidates_by_site: dict[str, list[str]] = defaultdict(list)
    for event_id, event in events.items():
        has_species = species in event["species"]
        if has_species != positive:
            continue
        if count_agreement is not None and not count_agreement.get(event_id, False):
            continue
        candidates_by_site[event["site_id"]].append(event_id)
    for site, event_ids in candidates_by_site.items():
        event_ids.sort(key=lambda event_id: rank(seed, f"{split}:{species}:{site}:{event_id}"))
    sites = sorted(
        candidates_by_site,
        key=lambda site: rank(seed, f"{split}:{species}:site:{site}"),
    )
    available_count = sum(len(event_ids) for event_ids in candidates_by_site.values())
    if available_count < sample_size:
        raise ValueError(
            f"insufficient {'positive' if positive else 'negative'} support "
            f"for {split}/{species}: {available_count} < {sample_size}"
        )
    candidates = []
    depth = 0
    while len(candidates) < sample_size:
        for site in sites:
            site_events = candidates_by_site[site]
            if depth < len(site_events):
                candidates.append(site_events[depth])
                if len(candidates) == sample_size:
                    break
        depth += 1
    return candidates[:sample_size]


def build_cohort(
    consensus: Path,
    all_images: Path,
    site_split: Path,
    metadata_directory: Path,
    download_manifest: Path,
    *,
    seed: int = 17,
    development_site_count: int = 36,
    top_species_count: int = 8,
    fit_per_class: int = 128,
    development_per_class: int = 128,
) -> dict[str, Any]:
    events, _, site_roles = _read_train_events(consensus, site_split)
    train_sites = {site for site, role in site_roles.items() if role == "train"}
    fit_sites, development_sites = split_sites(
        train_sites, seed=seed, development_site_count=development_site_count
    )
    source_paths = _read_source_paths(all_images, set(events))
    lila_species, lila_counts, lila_paths, _, _ = _read_lila_train_metadata(
        metadata_directory, download_manifest, train_sites, set(events)
    )

    eligible: dict[str, dict[str, Any]] = {}
    for event_id, event in events.items():
        if "human" in event["species"]:
            continue
        source_path_set = {path.casefold() for path in source_paths.get(event_id, set())}
        lila_path_set = {path.casefold() for path in lila_paths.get(event_id, set())}
        if not source_path_set or source_path_set != lila_path_set:
            continue
        if lila_species.get(event_id, set()) != event["species"]:
            continue
        eligible[event_id] = {
            "site_id": event["site"],
            "species": sorted(event["species"]),
            "source_counts": event["counts"],
            "lila_counts": lila_counts.get(event_id, {}),
            "image_paths": sorted(lila_paths[event_id]),
        }

    fit_events = {
        event_id: event
        for event_id, event in eligible.items()
        if event["site_id"] in fit_sites
    }
    development_events = {
        event_id: event
        for event_id, event in eligible.items()
        if event["site_id"] in development_sites
    }
    fit_support = Counter(
        species for event in fit_events.values() for species in event["species"]
    )
    selected_species = sorted(
        fit_support, key=lambda species: (-fit_support[species], species)
    )[:top_species_count]
    if len(selected_species) != top_species_count:
        raise ValueError("fit data has fewer supported species than requested")

    fold_queries: dict[str, list[dict[str, Any]]] = {"fit": [], "development": []}
    selected_event_ids: dict[str, set[str]] = {"fit": set(), "development": set()}
    event_rows = {"fit": fit_events, "development": development_events}
    query_size = {"fit": fit_per_class, "development": development_per_class}
    per_species: dict[str, dict[str, Any]] = {}

    for split_name, rows in event_rows.items():
        for species in selected_species:
            agreement = {
                event_id: event["source_counts"].get(species)
                == event["lila_counts"].get(species)
                for event_id, event in rows.items()
                if species in event["species"]
            }
            positives = select_balanced_event_ids(
                rows,
                species=species,
                positive=True,
                sample_size=query_size[split_name],
                seed=seed,
                split=split_name,
            )
            negatives = select_balanced_event_ids(
                rows,
                species=species,
                positive=False,
                sample_size=query_size[split_name],
                seed=seed,
                split=split_name,
            )
            count_positives = [event_id for event_id in positives if agreement[event_id]]
            count_bins = Counter(
                rows[event_id]["source_counts"][species] for event_id in count_positives
            )
            for task, event_ids, target in (
                ("presence", positives, "yes"),
                ("presence", negatives, "no"),
                ("count", count_positives, None),
            ):
                for event_id in event_ids:
                    selected_event_ids[split_name].add(event_id)
                    event = rows[event_id]
                    query = {
                        "query_id": f"{split_name}:{task}:{species}:{event_id}",
                        "event_id": event_id,
                        "site_id": event["site_id"],
                        "task": task,
                        "species": species,
                        "image_paths": event["image_paths"],
                        "options": ["no", "yes"] if task == "presence" else list(COUNT_BINS),
                        "target": target
                        if task == "presence"
                        else event["source_counts"][species],
                    }
                    fold_queries[split_name].append(query)
            per_species.setdefault(species, {})[split_name] = {
                "presence_positive_queries": len(positives),
                "presence_negative_queries": len(negatives),
                "count_queries_with_cross_file_agreement": len(count_positives),
                "count_bin_support": dict(sorted(count_bins.items())),
                "positive_fit_or_development_sites": len(
                    {rows[event_id]["site_id"] for event_id in positives}
                ),
            }

    if selected_event_ids["fit"] & selected_event_ids["development"]:
        raise ValueError("selected event IDs overlap across site folds")
    for _split_name, queries in fold_queries.items():
        queries.sort(key=lambda item: item["query_id"])
        if any(
            query["task"] == "count" and query["target"] not in COUNT_BINS
            for query in queries
        ):
            raise ValueError("count task contains a target outside the source's ordered bins")

    return {
        "schema_version": 1,
        "cohort_id": "snapshot-serengeti-image-question-multitask-pilot-v1",
        "status": "TRAIN_ONLY_EVENT_LEVEL_COHORT_BUILT_NOT_FIT_ADMITTED",
        "seed": seed,
        "site_split": {
            "source": "publisher-train sites only",
            "fit_site_count": len(fit_sites),
            "development_site_count": len(development_sites),
            "fit_site_ids_sha256": hashlib.sha256(
                "\n".join(sorted(fit_sites)).encode()
            ).hexdigest(),
            "development_site_ids_sha256": hashlib.sha256(
                "\n".join(sorted(development_sites)).encode()
            ).hexdigest(),
        },
        "selected_species_from_fit_sites_only": selected_species,
        "sampling": {
            "fit_positive_and_negative_queries_per_species": fit_per_class,
            "development_positive_and_negative_queries_per_species": development_per_class,
            "selection": (
                "deterministic site-stratified round-robin; SHA-256 ranks "
                "sites and events within each site"
            ),
            "count_rule": (
                "count auxiliary query included only when Dryad and LILA "
                "count bins agree"
            ),
            "event_is_unit": True,
            "images_are_not_independent_labels": True,
        },
        "folds": {
            split_name: {
                "unique_event_count": len(selected_event_ids[split_name]),
                "unique_site_count": len(
                    {
                        event_rows[split_name][event_id]["site_id"]
                        for event_id in selected_event_ids[split_name]
                    }
                ),
                "event_ids_sha256": hashlib.sha256(
                    "\n".join(sorted(selected_event_ids[split_name])).encode()
                ).hexdigest(),
                "query_count_by_task": dict(sorted(Counter(q["task"] for q in queries).items())),
                "unique_image_count": len(
                    {
                        path
                        for event_id in selected_event_ids[split_name]
                        for path in event_rows[split_name][event_id]["image_paths"]
                    }
                ),
                "queries": queries,
            }
            for split_name, queries in fold_queries.items()
        },
        "support_by_species": per_species,
        "leakage_checks": {
            "fit_development_site_overlap": False,
            "fit_development_event_overlap": False,
            "publisher_validation_labels_used": False,
            "sealed_audit_used": False,
            "human_tagged_events_included": False,
        },
        "source_hashes": {
            "consensus_md5": file_hash(consensus, "md5"),
            "all_images_sha256": file_hash(all_images, "sha256"),
            "site_split_sha256": file_hash(site_split, "sha256"),
            "download_manifest_sha256": file_hash(download_manifest, "sha256"),
            "cohort_builder_sha256": file_hash(Path(__file__), "sha256"),
        },
        "limits": [
            (
                "Internal development uses a holdout of publisher-train sites "
                "and is not blind validation."
            ),
            "DINOv2 LVD-142M overlap with Snapshot media is unknown.",
            "Count agreement is a cross-file consistency filter, not expert ground truth.",
            "This source tests image-plus-question decisions, not audio/video/sensor fusion.",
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
    parser.add_argument("--fit-per-class", type=int, default=128)
    parser.add_argument("--development-per-class", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite cohort: {args.output}")
    result = build_cohort(
        args.consensus,
        args.all_images,
        args.site_split,
        args.metadata_directory,
        args.download_manifest,
        seed=args.seed,
        development_site_count=args.development_site_count,
        top_species_count=args.top_species_count,
        fit_per_class=args.fit_per_class,
        development_per_class=args.development_per_class,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "cohort_id": result["cohort_id"],
                "species": result["selected_species_from_fit_sites_only"],
                "folds": {
                    name: {key: value for key, value in fold.items() if key != "queries"}
                    for name, fold in result["folds"].items()
                },
                "support_by_species": result["support_by_species"],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
