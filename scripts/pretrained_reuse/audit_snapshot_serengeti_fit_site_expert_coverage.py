"""Measure fit-site expert-label coverage without reading held-out sites."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.analyze_snapshot_serengeti_train_support import (
    COUNT_BINS,
    _canonical_species,
    _read_lila_train_metadata,
    _read_source_paths,
)
from scripts.pretrained_reuse.audit_snapshot_serengeti_internal_site_split import (
    _sha_ids,
    split_sites,
)

CONSENSUS_MD5 = "5ed2d32fd09127c178cf9dca8ccfd623"
ALL_IMAGES_SHA256 = "e6e130b76060d19f90fb28ef12ec81fb5a652ac894fa77f5142b2711455558ba"
SITE_SPLIT_SHA256 = "769281406407271a9f359c2d48013eb357c88d784f1533beb5ce85f7fcb20d7e"
LILA_MANIFEST_SHA256 = "bd2a8982f855284fedba075622596c1b8af817f612e087ba8bc74bd91b48667f"
GOLD_SHA256 = "87aa1191eec51049473fe47bfb313838d4a726589236cdd89620ae48634a9501"
COHORT_SHA256 = "6999f4c0c7ac13c0225d5cb8b28a7ac7db8afdcbb0792e41b4fe8dd394173724"
FIT_SITE_IDS_SHA256 = "93292c3177d65b55a8868abc4bf3bf620026a1e7e3c5549ef4a46dc12de4e08d"
FIT_EVENT_IDS_SHA256 = "238cbbe9826829ba20e4f74ebcf74fb6390cd8e73d033747439471aaa015e12d"
EXPECTED_SPECIES = {
    "buffalo",
    "elephant",
    "gazellegrants",
    "gazellethomsons",
    "giraffe",
    "impala",
    "wildebeest",
    "zebra",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_fit_expert_rows(
    expert_path: Path, eligible_fit_event_ids: set[str]
) -> dict[str, dict[str, str]]:
    expert: dict[str, dict[str, str]] = defaultdict(dict)
    with expert_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            event_id = row.get("CaptureEventID", "").strip()
            if event_id not in eligible_fit_event_ids:
                continue
            species = _canonical_species(row.get("Species", ""))
            count_bin = row.get("Count", "").strip()
            if not species or species in expert[event_id]:
                raise ValueError(f"duplicate/empty expert species row: {event_id}")
            if species != "impossible" and count_bin not in COUNT_BINS:
                raise ValueError(f"invalid expert count bin: {event_id}/{species}")
            expert[event_id][species] = count_bin
    return dict(expert)


def _read_fit_events(
    consensus_path: Path, site_split_path: Path
) -> tuple[dict[str, dict[str, Any]], set[str], set[str], set[str]]:
    if hashlib.md5(consensus_path.read_bytes()).hexdigest() != CONSENSUS_MD5:
        raise ValueError("pinned consensus_data.csv MD5 mismatch")
    split_bytes = site_split_path.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != SITE_SPLIT_SHA256:
        raise ValueError("publisher site split SHA-256 mismatch")
    split_document = json.loads(split_bytes)
    train_sites = set(split_document["splits"]["train"])
    validation_sites = set(split_document["splits"]["val"])
    if not train_sites or not validation_sites or train_sites & validation_sites:
        raise ValueError("publisher site split is empty or overlapping")
    fit_sites, development_sites = split_sites(
        train_sites, seed=17, development_site_count=36
    )

    with consensus_path.open(encoding="utf-8-sig", newline="") as stream:
        events = _parse_fit_consensus_rows(csv.DictReader(stream), fit_sites)

    return events, train_sites, fit_sites, development_sites


def _parse_fit_consensus_rows(
    rows: Any, fit_sites: set[str]
) -> dict[str, dict[str, Any]]:
    """Parse labels only after rejecting every row outside frozen fit sites."""
    events: dict[str, dict[str, Any]] = {}
    for row in rows:
        site = row["SiteID"].strip()
        if site not in fit_sites:
            continue
        event_id = row["CaptureEventID"].strip()
        species = _canonical_species(row["Species"].strip())
        count_bin = row["Count"].strip()
        if not event_id or not species or count_bin not in COUNT_BINS:
            raise ValueError("fit-site consensus contains an invalid event/species/count")
        try:
            image_count = int(row["NumImages"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid image count for fit event {event_id}") from exc
        event = events.setdefault(
            event_id,
            {"site": site, "species": set(), "counts": {}, "num_images": image_count},
        )
        if event["site"] != site or event["num_images"] != image_count:
            raise ValueError(f"fit event identity conflict: {event_id}")
        if species in event["species"]:
            raise ValueError(f"duplicate fit event/species row: {event_id}/{species}")
        event["species"].add(species)
        event["counts"][species] = count_bin
    return events


def _new_stratum() -> dict[str, Any]:
    return {
        "eligible_events": set(),
        "eligible_sites": set(),
        "lila_count_agreement_events": set(),
        "selected_positive_events": set(),
        "selected_positive_sites": set(),
        "selected_count_query_events": set(),
        "selected_count_query_sites": set(),
        "expert_comparable_events": set(),
        "expert_comparable_sites": set(),
        "expert_exact_events": set(),
        "expert_exact_sites": set(),
        "expert_mismatch_events": set(),
        "expert_mismatch_sites": set(),
        "expert_species_absent_events": set(),
        "expert_species_absent_sites": set(),
        "expert_event_missing_events": set(),
        "expert_event_missing_sites": set(),
        "expert_impossible_events": set(),
        "expert_impossible_sites": set(),
        "expert_count_missing_events": set(),
        "expert_count_missing_sites": set(),
        "expert_confusion": Counter(),
    }


def summarize_fit_site_coverage(
    *,
    events: dict[str, dict[str, Any]],
    source_paths: dict[str, set[str]],
    lila_species: dict[str, set[str]],
    lila_counts: dict[str, dict[str, str]],
    lila_paths: dict[str, set[str]],
    fit_sites: set[str],
    selected_queries: list[dict[str, Any]],
    expert: dict[str, dict[str, str]],
) -> dict[str, Any]:
    eligible: dict[str, dict[str, Any]] = {}
    for event_id, event in events.items():
        if event["site"] not in fit_sites or "human" in event["species"]:
            continue
        paths = {path.casefold() for path in source_paths.get(event_id, set())}
        lila_event_paths = {path.casefold() for path in lila_paths.get(event_id, set())}
        if not paths or paths != lila_event_paths:
            continue
        if lila_species.get(event_id, set()) != event["species"]:
            continue
        eligible[event_id] = event

    selected_positive: set[tuple[str, str]] = set()
    selected_count_queries: set[tuple[str, str]] = set()
    seen_query_ids: set[str] = set()
    for query in selected_queries:
        task = query.get("task")
        if task not in {"presence", "count"}:
            continue
        event_id = str(query["event_id"])
        species = _canonical_species(str(query["species"]))
        query_id = str(query["query_id"])
        if query_id in seen_query_ids:
            raise ValueError(f"duplicate selected query ID: {query_id}")
        seen_query_ids.add(query_id)
        if event_id not in eligible:
            raise ValueError(f"selected fit query is outside eligible fit sites: {query_id}")
        if query.get("site_id") != eligible[event_id]["site"]:
            raise ValueError(f"selected query site mismatch: {query_id}")
        if species not in EXPECTED_SPECIES:
            raise ValueError(f"unexpected selected species: {species}")
        source_species = eligible[event_id]["species"]
        source_counts = eligible[event_id]["counts"]
        if task == "presence":
            expected = "yes" if species in source_species else "no"
            if str(query["target"]).strip().casefold() != expected:
                raise ValueError(f"selected presence target differs from source: {query_id}")
            if expected == "yes":
                selected_positive.add((event_id, species))
        else:
            if species not in source_counts:
                raise ValueError(f"selected count query is not a positive species row: {query_id}")
            if str(query["target"]).strip() != source_counts[species]:
                raise ValueError(f"selected count target differs from source: {query_id}")
            if source_counts[species] != lila_counts.get(event_id, {}).get(species, ""):
                raise ValueError(f"selected count query lacks cross-file agreement: {query_id}")
            selected_count_queries.add((event_id, species))

    strata: dict[tuple[str, str], dict[str, Any]] = {}
    totals = Counter()
    for event_id, event in eligible.items():
        site = event["site"]
        for species, source_bin in event["counts"].items():
            if species not in EXPECTED_SPECIES:
                continue
            key = (species, source_bin)
            row = strata.setdefault(key, _new_stratum())
            row["eligible_events"].add(event_id)
            row["eligible_sites"].add(site)
            if source_bin == lila_counts.get(event_id, {}).get(species, ""):
                row["lila_count_agreement_events"].add(event_id)
            if (event_id, species) in selected_positive:
                row["selected_positive_events"].add(event_id)
                row["selected_positive_sites"].add(site)
            if (event_id, species) in selected_count_queries:
                row["selected_count_query_events"].add(event_id)
                row["selected_count_query_sites"].add(site)

            if event_id not in expert:
                row["expert_event_missing_events"].add(event_id)
                row["expert_event_missing_sites"].add(site)
            elif "impossible" in expert[event_id]:
                row["expert_impossible_events"].add(event_id)
                row["expert_impossible_sites"].add(site)
            elif species not in expert[event_id]:
                row["expert_species_absent_events"].add(event_id)
                row["expert_species_absent_sites"].add(site)
            else:
                expert_bin = expert[event_id][species]
                if not expert_bin:
                    row["expert_count_missing_events"].add(event_id)
                    row["expert_count_missing_sites"].add(site)
                else:
                    row["expert_comparable_events"].add(event_id)
                    row["expert_comparable_sites"].add(site)
                    row["expert_confusion"][f"{source_bin} -> {expert_bin}"] += 1
                    if source_bin == expert_bin:
                        row["expert_exact_events"].add(event_id)
                        row["expert_exact_sites"].add(site)
                    else:
                        row["expert_mismatch_events"].add(event_id)
                        row["expert_mismatch_sites"].add(site)

    for (_species, _count_bin), row in strata.items():
        totals["eligible_species_event_pairs"] += len(row["eligible_events"])
        totals["lila_count_agreement_pairs"] += len(row["lila_count_agreement_events"])
        totals["selected_positive_species_event_pairs"] += len(row["selected_positive_events"])
        totals["selected_count_query_pairs"] += len(row["selected_count_query_events"])
        totals["expert_comparable_pairs"] += len(row["expert_comparable_events"])
        totals["expert_exact_pairs"] += len(row["expert_exact_events"])

    def finalize(row: dict[str, Any]) -> dict[str, Any]:
        result = {
            f"{name.removesuffix('_events')}_events": len(value)
            for name, value in row.items()
            if name.endswith("_events")
        }
        site_fields = [name for name in row if name.endswith("_sites")]
        for name in site_fields:
            result[name.removesuffix("_sites") + "_site_count"] = len(row[name])
        comparable = result["expert_comparable_events"]
        result["expert_exact_fraction"] = (
            result["expert_exact_events"] / comparable if comparable else None
        )
        result["expert_confusion_pairs"] = dict(sorted(row["expert_confusion"].items()))
        if not result["eligible_events"]:
            result["expert_coverage_status"] = "NO_ELIGIBLE_TRAIN_ROWS"
        elif not comparable:
            result["expert_coverage_status"] = "NO_COMPARABLE_EXPERT_RECORDS"
        else:
            result["expert_coverage_status"] = "DESCRIPTIVE_EXPOSED_COMPARISON_ONLY"
        return result

    output_strata = {
        f"{species}|{count_bin}": finalize(
            strata.get((species, count_bin), _new_stratum())
        )
        for species in sorted(EXPECTED_SPECIES)
        for count_bin in COUNT_BINS
    }
    by_count_bin: dict[str, dict[str, Any]] = {}
    for count_bin in COUNT_BINS:
        bin_rows = [
            strata[(species, count_bin)]
            for species in EXPECTED_SPECIES
            if (species, count_bin) in strata
        ]
        eligible_pairs = sum(len(row["eligible_events"]) for row in bin_rows)
        selected_pairs = sum(len(row["selected_positive_events"]) for row in bin_rows)
        selected_queries = sum(len(row["selected_count_query_events"]) for row in bin_rows)
        expert_pairs = sum(len(row["expert_comparable_events"]) for row in bin_rows)
        exact_pairs = sum(len(row["expert_exact_events"]) for row in bin_rows)
        by_count_bin[count_bin] = {
            "eligible_species_event_pairs": eligible_pairs,
            "eligible_species_site_pairs": sum(len(row["eligible_sites"]) for row in bin_rows),
            "eligible_camera_sites": len(
                set().union(*(row["eligible_sites"] for row in bin_rows))
            ),
            "selected_positive_species_event_pairs": selected_pairs,
            "selected_positive_species_site_pairs": sum(
                len(row["selected_positive_sites"]) for row in bin_rows
            ),
            "selected_positive_camera_sites": len(
                set().union(*(row["selected_positive_sites"] for row in bin_rows))
            ),
            "selected_count_query_pairs": selected_queries,
            "selected_count_query_species_site_pairs": sum(
                len(row["selected_count_query_sites"]) for row in bin_rows
            ),
            "selected_count_query_camera_sites": len(
                set().union(*(row["selected_count_query_sites"] for row in bin_rows))
            ),
            "expert_comparable_pairs": expert_pairs,
            "expert_comparable_species_site_pairs": sum(
                len(row["expert_comparable_sites"]) for row in bin_rows
            ),
            "expert_comparable_camera_sites": len(
                set().union(*(row["expert_comparable_sites"] for row in bin_rows))
            ),
            "expert_exact_pairs": exact_pairs,
            "expert_mismatch_pairs": sum(len(row["expert_mismatch_events"]) for row in bin_rows),
            "expert_coverage_fraction": expert_pairs / eligible_pairs if eligible_pairs else None,
            "expert_exact_fraction": exact_pairs / expert_pairs if expert_pairs else None,
            "expert_confusion_pairs": dict(
                sorted(
                    sum((row["expert_confusion"] for row in bin_rows), Counter()).items()
                )
            ),
        }
    selected_event_ids = {event_id for event_id, _ in selected_positive}
    count_event_ids = {event_id for event_id, _ in selected_count_queries}
    expert_event_ids = set(eligible) & expert.keys()
    impossible_event_ids = {
        event_id for event_id in expert_event_ids if "impossible" in expert[event_id]
    }
    return {
        "fit_population": {
            "eligible_events": len(eligible),
            "eligible_sites": len({event["site"] for event in eligible.values()}),
            "eligible_species_event_pairs_for_selected_species": totals[
                "eligible_species_event_pairs"
            ],
            "lila_count_agreement_pairs": totals["lila_count_agreement_pairs"],
            "selected_positive_species_event_pairs": totals[
                "selected_positive_species_event_pairs"
            ],
            "selected_positive_events": len(selected_event_ids),
            "selected_count_query_pairs": totals["selected_count_query_pairs"],
            "selected_count_query_events": len(count_event_ids),
            "expert_comparable_pairs": totals["expert_comparable_pairs"],
            "expert_exact_pairs": totals["expert_exact_pairs"],
            "expert_mismatch_pairs": totals["expert_comparable_pairs"]
            - totals["expert_exact_pairs"],
            "expert_exact_fraction": (
                totals["expert_exact_pairs"] / totals["expert_comparable_pairs"]
                if totals["expert_comparable_pairs"]
                else None
            ),
            "expert_source_events": len(expert_event_ids),
            "expert_source_sites": len(
                {eligible[event_id]["site"] for event_id in expert_event_ids}
            ),
            "expert_impossible_events": len(impossible_event_ids),
        },
        "by_species_source_count_bin": output_strata,
        "aggregate_by_source_count_bin": by_count_bin,
        "scope": {
            "sites_used": len(fit_sites),
            "development_sites_read": False,
            "publisher_validation_read": False,
            "sealed_audit_read": False,
            "media_opened": False,
            "model_loaded": False,
            "gpu_used": False,
        },
        "limitations": [
            "The expert subset is exposed source metadata, not an independent blind test.",
            "Exact-bin agreement does not imply correct visual observability or ground truth.",
            (
                "Counts are event/site coverage, not population estimates; selected "
                "queries are not a probability sample."
            ),
            "The fit-only audit does not authorize relabeling or product-quality claims.",
        ],
    }


def run_audit(
    *,
    consensus_path: Path,
    all_images_path: Path,
    site_split_path: Path,
    metadata_directory: Path,
    download_manifest_path: Path,
    cohort_path: Path,
    expert_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {output_path}")
    hashes = {
        "consensus_md5": hashlib.md5(consensus_path.read_bytes()).hexdigest(),
        "all_images_sha256": sha256_file(all_images_path),
        "site_split_sha256": sha256_file(site_split_path),
        "download_manifest_sha256": sha256_file(download_manifest_path),
        "cohort_sha256": sha256_file(cohort_path),
        "expert_sha256": sha256_file(expert_path),
    }
    expected = {
        "consensus_md5": CONSENSUS_MD5,
        "all_images_sha256": ALL_IMAGES_SHA256,
        "site_split_sha256": SITE_SPLIT_SHA256,
        "download_manifest_sha256": LILA_MANIFEST_SHA256,
        "cohort_sha256": COHORT_SHA256,
        "expert_sha256": GOLD_SHA256,
    }
    for name, value in expected.items():
        if hashes[name] != value:
            raise ValueError(f"pinned input hash mismatch for {name}")

    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    selected_species = {
        _canonical_species(item) for item in cohort["selected_species_from_fit_sites_only"]
    }
    if selected_species != EXPECTED_SPECIES:
        raise ValueError("scale4x cohort selected species differ from the pinned task")
    fit_queries = cohort["folds"]["fit"]["queries"]
    if sum(query["task"] == "presence" for query in fit_queries) != 8192:
        raise ValueError("unexpected scale4x fit presence-query count")
    if sum(query["task"] == "count" for query in fit_queries) != 3930:
        raise ValueError("unexpected scale4x fit count-query count")

    events, publisher_train_sites, fit_sites, development_sites = _read_fit_events(
        consensus_path, site_split_path
    )
    if len(fit_sites) != 143 or _sha_ids(fit_sites) != FIT_SITE_IDS_SHA256:
        raise ValueError("fit-site group set differs from the frozen 143-site split")
    source_paths = _read_source_paths(all_images_path, set(events))
    lila_species, lila_counts, lila_paths, _, _ = _read_lila_train_metadata(
        metadata_directory,
        download_manifest_path,
        fit_sites,
        set(events),
    )

    provisional_eligible_fit_ids = {
        event_id
        for event_id, event in events.items()
        if event["site"] in fit_sites
        and "human" not in event["species"]
        and {p.casefold() for p in source_paths.get(event_id, set())}
        == {p.casefold() for p in lila_paths.get(event_id, set())}
        and bool(source_paths.get(event_id))
        and lila_species.get(event_id, set()) == event["species"]
    }
    if (
        len(provisional_eligible_fit_ids) != 180437
        or _sha_ids(provisional_eligible_fit_ids) != FIT_EVENT_IDS_SHA256
    ):
        raise ValueError("eligible fit event population differs from the frozen site-split audit")
    expert = _read_fit_expert_rows(expert_path, provisional_eligible_fit_ids)
    result = summarize_fit_site_coverage(
        events=events,
        source_paths=source_paths,
        lila_species=lila_species,
        lila_counts=lila_counts,
        lila_paths=lila_paths,
        fit_sites=fit_sites,
        selected_queries=fit_queries,
        expert=expert,
    )
    if result["fit_population"]["eligible_events"] != 180437:
        raise ValueError("audited population size changed during summary")
    result.update(
        {
            "schema_version": 1,
            "audit_id": "snapshot-serengeti-fit-site-expert-coverage-20261206-attempt-01",
            "status": "FIT_SITE_EXPERT_COVERAGE_DIAGNOSTIC_NOT_GOLD_EVALUATION",
            "source_commit": "ee6098f8a104de2bcaff540394950636d5ba0c4d",
            "analysis_script_sha256": sha256_file(Path(__file__)),
            "inputs_sha256": hashes,
            "fit_site_ids_sha256": _sha_ids(fit_sites),
            "fit_event_ids_sha256": _sha_ids(provisional_eligible_fit_ids),
            "selected_cohort_queries": len(fit_queries),
            "selected_cohort_fit_event_count": cohort["folds"]["fit"]["unique_event_count"],
            "development_site_count": len(development_sites),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--all-images", type=Path, required=True)
    parser.add_argument("--site-split", type=Path, required=True)
    parser.add_argument("--metadata-directory", type=Path, required=True)
    parser.add_argument("--download-manifest", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(
        consensus_path=args.consensus,
        all_images_path=args.all_images,
        site_split_path=args.site_split,
        metadata_directory=args.metadata_directory,
        download_manifest_path=args.download_manifest,
        cohort_path=args.cohort,
        expert_path=args.expert,
        output_path=args.output,
    )
    print(json.dumps(result["fit_population"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
