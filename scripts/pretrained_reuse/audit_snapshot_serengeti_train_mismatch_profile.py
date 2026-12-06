"""Profile train-only Snapshot Serengeti species-set disagreements by site."""

from __future__ import annotations

import argparse
import gc
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_snapshot_serengeti_lila_index import (
    SEASONS,
    _canonical_species,
    _load_season,
    read_consensus,
    read_split,
)


def profile_train_species_mismatches(
    source_events: dict[str, dict[str, Any]],
    observed_by_subject: dict[str, set[str]],
    train_sites: set[str],
) -> dict[str, Any]:
    """Summarize train-only expected/observed category set gaps after canonicalization."""
    result: dict[str, Any] = {
        "train_source_events": 0,
        "source_human_excluded_events": 0,
        "matched_nonhuman_events": 0,
        "exact_species_set_matches": 0,
        "species_set_mismatches": 0,
        "missing_lila_subjects": 0,
        "lila_train_subjects": len(observed_by_subject),
        "lila_only_nonempty_subjects": 0,
        "lila_human_only_mismatch_events": 0,
        "difference_cardinality": {},
        "missing_species_frequency": {},
        "extra_species_frequency": {},
        "gap_signatures": {},
        "mismatches_by_train_site": {},
    }
    difference_cardinality: Counter[str] = Counter()
    missing_species: Counter[str] = Counter()
    extra_species: Counter[str] = Counter()
    signatures: Counter[str] = Counter()
    by_site: Counter[str] = Counter()
    matched_source_subjects: set[str] = set()

    for subject, event in source_events.items():
        site = event["site"]
        if site not in train_sites:
            continue
        result["train_source_events"] += 1
        expected = {_canonical_species(name) for name in event["species"]}
        if "human" in expected:
            result["source_human_excluded_events"] += 1
            continue

        result["matched_nonhuman_events"] += 1
        observed_raw = observed_by_subject.get(subject)
        if observed_raw is None:
            result["missing_lila_subjects"] += 1
            continue
        matched_source_subjects.add(subject)
        observed = {
            _canonical_species(name) for name in observed_raw if name != "empty"
        }
        if expected == observed:
            result["exact_species_set_matches"] += 1
            continue

        result["species_set_mismatches"] += 1
        missing = expected - observed
        extra = observed - expected
        missing_species.update(missing)
        extra_species.update(extra)
        difference_cardinality[str(len(missing) + len(extra))] += 1
        missing_text = ",".join(sorted(missing)) or "-"
        extra_text = ",".join(sorted(extra)) or "-"
        signatures[f"missing={missing_text};extra={extra_text}"] += 1
        by_site[site] += 1
        if "human" in observed and "human" not in expected:
            result["lila_human_only_mismatch_events"] += 1

    result["lila_only_nonempty_subjects"] = sum(
        subject not in source_events
        and any(name != "empty" for name in names)
        for subject, names in observed_by_subject.items()
    )
    result["difference_cardinality"] = dict(sorted(difference_cardinality.items()))
    result["missing_species_frequency"] = dict(sorted(missing_species.items()))
    result["extra_species_frequency"] = dict(sorted(extra_species.items()))
    result["gap_signatures"] = dict(
        sorted(signatures.items(), key=lambda item: (-item[1], item[0]))[:100]
    )
    result["mismatches_by_train_site"] = dict(sorted(by_site.items()))
    result["matched_nonhuman_subjects"] = len(matched_source_subjects)
    return result


def collect_train_lila_species(
    metadata_directory: Path,
    train_sites: set[str],
    source_events: dict[str, dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Read only annotations whose camera location belongs to publisher train."""
    observed: dict[str, set[str]] = defaultdict(set)
    subject_sites: dict[str, str] = {}
    subject_archives: dict[str, set[str]] = defaultdict(set)
    annotation_rows_seen = 0
    train_annotation_rows = 0
    source_site_mismatches = 0

    for filename in SEASONS:
        data = _load_season(metadata_directory / filename)
        categories = {item["id"]: item["name"] for item in data["categories"]}
        for annotation in data["annotations"]:
            annotation_rows_seen += 1
            site = annotation.get("location")
            if site not in train_sites:
                continue
            train_annotation_rows += 1
            subject = annotation["subject_id"]
            subject_labels = observed.setdefault(subject, set())
            category = categories[annotation["category_id"]]
            if category.casefold() == "empty":
                continue
            prior_site = subject_sites.setdefault(subject, site)
            if prior_site != site:
                raise ValueError(f"LILA subject crosses sites: {subject}")
            source_event = source_events.get(subject)
            if source_event is not None and source_event["site"] != site:
                source_site_mismatches += 1
            subject_labels.add(category)
            subject_archives[subject].add(filename)
        del data
        gc.collect()

    duplicate_archive_subjects = sum(
        len(archives) > 1 for archives in subject_archives.values()
    )
    return dict(observed), {
        "archives": list(SEASONS),
        "train_sites": len(train_sites),
        "all_archive_annotation_rows_parsed": annotation_rows_seen,
        "train_site_annotation_rows_aggregated": train_annotation_rows,
        "train_subjects": len(observed),
        "source_site_mismatches": source_site_mismatches,
        "subjects_repeated_across_season_archives": duplicate_archive_subjects,
    }


def audit_train_mismatch_profile(
    metadata_directory: Path,
    site_split_path: Path,
    consensus_path: Path,
) -> dict[str, Any]:
    train_sites, _validation_sites = read_split(site_split_path)
    source_events = read_consensus(consensus_path)
    observed, collection = collect_train_lila_species(
        metadata_directory, train_sites, source_events
    )
    profile = profile_train_species_mismatches(source_events, observed, train_sites)
    return {
        "status": "TRAIN_ONLY_SPECIES_MISMATCH_PROFILE",
        "fit_admitted": False,
        "validation_labels_aggregated": False,
        "sealed_audit_accessed": False,
        "media_or_model_loaded": False,
        "gpu_used": False,
        "normalization": "existing LILA crosswalk canonicalizer; no new aliases",
        "collection": collection,
        "profile": profile,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-directory", type=Path, required=True)
    parser.add_argument("--site-split", type=Path, required=True)
    parser.add_argument("--consensus", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            audit_train_mismatch_profile(
                args.metadata_directory, args.site_split, args.consensus
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
