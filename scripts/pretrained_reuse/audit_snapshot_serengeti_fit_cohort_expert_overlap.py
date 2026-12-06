"""Compare selected fit-cohort consensus labels with available expert rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

COHORT_SHA256 = "b82c49ba9027fefa6118f3c63c35793ada36bb84745067bc0d5f1ab2dd806e3f"
CONSENSUS_SHA256 = "1cffda9c0dbc71596b1d258f569d1c0fc7f46e2bde2e95e9e0378d379b4c5180"
GOLD_SHA256 = "87aa1191eec51049473fe47bfb313838d4a726589236cdd89620ae48634a9501"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson_interval(successes: int, trials: int) -> list[float] | None:
    """Return a descriptive 95% Wilson interval; it is not a sampling claim."""
    if trials == 0:
        return None
    z = 1.959963984540054
    rate = successes / trials
    denominator = 1 + z * z / trials
    center = (rate + z * z / (2 * trials)) / denominator
    half_width = z * math.sqrt(
        rate * (1 - rate) / trials + z * z / (4 * trials * trials)
    ) / denominator
    return [center - half_width, center + half_width]


def _canonical_species(name: str) -> str:
    return name.strip().casefold()


def _read_selected_rows(path: Path, selected_event_ids: set[str]) -> list[dict[str, str]]:
    """Retain only rows matching the fit cohort; never retain held-out rows."""
    selected_rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("CaptureEventID", "") in selected_event_ids:
                selected_rows.append(row)
    return selected_rows


def _summarize_task_target_agreement(
    fit_queries: list[dict[str, Any]],
    consensus: dict[str, dict[str, str]],
    expert: dict[str, dict[str, str]],
    impossible: set[str],
) -> dict[str, Any]:
    """Compare the actual fit-query targets with source-expert targets."""
    by_task: dict[str, dict[str, Any]] = {}
    mismatches: list[dict[str, str]] = []
    task_event_sites: dict[str, dict[str, str]] = defaultdict(dict)
    fit_task_event_sites: dict[str, dict[str, str]] = defaultdict(dict)
    species_event_sites: dict[str, dict[str, dict[str, str]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    seen_query_ids: set[str] = set()
    for query in fit_queries:
        task = query.get("task")
        if task not in {"presence", "count"}:
            continue
        event_id = query["event_id"]
        species = _canonical_species(query["species"])
        query_id = query["query_id"]
        if query_id in seen_query_ids:
            raise ValueError(f"duplicate fit query ID: {query_id}")
        seen_query_ids.add(query_id)
        site_id = str(query["site_id"])
        previous_site = fit_task_event_sites[task].setdefault(event_id, site_id)
        if previous_site != site_id:
            raise ValueError(f"fit event crosses sites in task queries: {event_id}")
        task_stats = by_task.setdefault(
            task,
            {
                "fit_queries": 0,
                "expert_comparable_queries": 0,
                "excluded_impossible_event_queries": 0,
                "excluded_count_queries_without_shared_species": 0,
                "compared_queries": 0,
                "exact_matches": 0,
                "mismatches": 0,
                "by_species": {},
            },
        )
        task_stats["fit_queries"] += 1
        if event_id in impossible or event_id not in expert:
            if event_id in impossible:
                task_stats["excluded_impossible_event_queries"] += 1
            continue
        task_stats["expert_comparable_queries"] += 1
        consensus_species = consensus.get(event_id, {})
        if task == "presence":
            source_target = "yes" if species in consensus_species else "no"
            cohort_target = str(query["target"]).strip().casefold()
            if cohort_target != source_target:
                raise ValueError(f"presence target differs from consensus: {query['query_id']}")
            expert_target = "yes" if species in expert[event_id] else "no"
        else:
            if species not in consensus_species or species not in expert[event_id]:
                task_stats["excluded_count_queries_without_shared_species"] += 1
                continue
            cohort_target = str(query["target"]).strip()
            source_target = consensus_species[species]
            if cohort_target != source_target:
                raise ValueError(f"count target differs from consensus: {query['query_id']}")
            expert_target = expert[event_id][species]

        stats = task_stats
        task_event_sites[task][event_id] = site_id
        species_event_sites[task][species][event_id] = site_id
        species_stats = stats["by_species"].setdefault(
            species, {"compared_queries": 0, "exact_matches": 0, "mismatches": 0}
        )
        exact = cohort_target == expert_target
        stats["compared_queries"] += 1
        stats["exact_matches"] += int(exact)
        stats["mismatches"] += int(not exact)
        species_stats["compared_queries"] += 1
        species_stats["exact_matches"] += int(exact)
        species_stats["mismatches"] += int(not exact)
        if not exact:
            mismatches.append(
                {
                    "query_id": query["query_id"],
                    "task": task,
                    "species": species,
                    "cohort_target": cohort_target,
                    "expert_target": expert_target,
                }
            )

    for stats in by_task.values():
        count = stats["compared_queries"]
        stats["exact_match_fraction"] = stats["exact_matches"] / count if count else None
    for task, stats in by_task.items():
        stats["fit_unique_events"] = len(fit_task_event_sites[task])
        stats["fit_unique_sites"] = len(set(fit_task_event_sites[task].values()))
        stats["compared_unique_events"] = len(task_event_sites[task])
        stats["compared_unique_sites"] = len(set(task_event_sites[task].values()))
        for species, species_stats in stats["by_species"].items():
            count = species_stats["compared_queries"]
            species_stats["exact_match_fraction"] = (
                species_stats["exact_matches"] / count if count else None
            )
            species_stats["compared_unique_events"] = len(
                species_event_sites[task][species]
            )
            species_stats["compared_unique_sites"] = len(
                set(species_event_sites[task][species].values())
            )
    return {"by_task": by_task, "mismatch_queries": mismatches}


def summarize_fit_overlap(
    cohort: dict[str, Any],
    consensus_rows: list[dict[str, str]],
    expert_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Summarize only events listed in the frozen cohort's fit fold."""
    fit = cohort["folds"]["fit"]
    selected_rows = fit["queries"]
    selected_event_ids = {row["event_id"] for row in selected_rows}
    if not selected_event_ids:
        raise ValueError("fit cohort has no events")

    consensus: dict[str, dict[str, str]] = defaultdict(dict)
    expert: dict[str, dict[str, str]] = defaultdict(dict)
    for row in consensus_rows:
        event_id = row.get("CaptureEventID", "")
        if event_id not in selected_event_ids:
            continue
        species = _canonical_species(row.get("Species", ""))
        if not species or species in consensus[event_id]:
            raise ValueError(f"duplicate/empty fit consensus species for {event_id}")
        consensus[event_id][species] = row.get("Count", "").strip()
    for row in expert_rows:
        event_id = row.get("CaptureEventID", "")
        if event_id not in selected_event_ids:
            continue
        species = _canonical_species(row.get("Species", ""))
        if not species or species in expert[event_id]:
            raise ValueError(f"duplicate/empty fit expert species for {event_id}")
        expert[event_id][species] = row.get("Count", "").strip()

    overlap = selected_event_ids & expert.keys()
    impossible = {
        event_id for event_id in overlap if "impossible" in expert[event_id]
    }
    comparable = overlap - impossible
    exact_species = sum(
        set(consensus[event_id]) == set(expert[event_id])
        for event_id in comparable
    )
    count_pairs = [
        (consensus[event_id][species], expert[event_id][species])
        for event_id in comparable
        for species in set(consensus[event_id]) & set(expert[event_id])
    ]
    exact_count = sum(predicted == reference for predicted, reference in count_pairs)
    task_target_agreement = _summarize_task_target_agreement(
        selected_rows, consensus, expert, impossible
    )
    pair_confusion = Counter(
        f"{predicted} -> {reference}" for predicted, reference in count_pairs
    )
    overlap_hash = hashlib.sha256("\n".join(sorted(overlap)).encode()).hexdigest()

    return {
        "scope": {
            "selected_fit_events": len(selected_event_ids),
            "selected_fit_sites": fit["unique_site_count"],
            "expert_overlap_events": len(overlap),
            "publisher_validation_labels_analyzed": False,
            "sealed_audit_used": False,
            "model_predictions_used": False,
            "media_opened": False,
        },
        "species_set_agreement": {
            "impossible_expert_events": len(impossible),
            "comparable_events": len(comparable),
            "exact_matches": exact_species,
            "fraction": exact_species / len(comparable) if comparable else None,
            "descriptive_wilson_95_interval": wilson_interval(
                exact_species, len(comparable)
            ),
            "matched_event_ids_sha256": overlap_hash,
        },
        "count_bin_agreement": {
            "shared_species_event_pairs": len(count_pairs),
            "exact_matches": exact_count,
            "fraction": exact_count / len(count_pairs) if count_pairs else None,
            "confusion_pairs": dict(sorted(pair_confusion.items())),
        },
        "task_target_agreement": task_target_agreement,
        "limits": [
            (
                "Expert overlap is sparse and the cohort was selected for balanced "
                "model questions, not as a representative expert audit."
            ),
            "Observed fractions are not population estimates or model accuracy.",
            "Expert rows are public/exposed development data, not blind evaluation.",
            "Disagreements require image adjudication; none was performed.",
            "Only fit-cohort event IDs were analyzed; other rows were ignored.",
        ],
    }


def run_audit(
    cohort_path: Path,
    consensus_path: Path,
    expert_path: Path,
    output_path: Path,
    *,
    expected_cohort_sha256: str = COHORT_SHA256,
    audit_id: str = "snapshot-serengeti-fit-cohort-expert-overlap-20261206",
) -> dict[str, Any]:
    expected = {
        cohort_path: expected_cohort_sha256,
        consensus_path: CONSENSUS_SHA256,
        expert_path: GOLD_SHA256,
    }
    hashes = {str(path): sha256_file(path) for path in expected}
    for path, expected_hash in expected.items():
        if hashes[str(path)] != expected_hash:
            raise ValueError(f"pinned input hash mismatch: {path}")
    if output_path.exists():
        raise FileExistsError(f"audit output already exists: {output_path}")

    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    selected_event_ids = {
        row["event_id"] for row in cohort["folds"]["fit"]["queries"]
    }
    consensus_rows = _read_selected_rows(consensus_path, selected_event_ids)
    expert_rows = _read_selected_rows(expert_path, selected_event_ids)
    summary = summarize_fit_overlap(cohort, consensus_rows, expert_rows)
    report = {
        "schema_version": 1,
        "audit_id": audit_id,
        "status": "FIT_ONLY_METADATA_DIAGNOSTIC_NOT_REPRESENTATIVE_GOLD_EVALUATION",
        "input_sha256": hashes,
        **summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-cohort-sha256",
        default=COHORT_SHA256,
        help="Explicitly pin a different cohort while preserving the baseline default.",
    )
    parser.add_argument(
        "--audit-id",
        default="snapshot-serengeti-fit-cohort-expert-overlap-20261206",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run_audit(
                args.cohort,
                args.consensus,
                args.expert,
                args.output,
                expected_cohort_sha256=args.expected_cohort_sha256,
                audit_id=args.audit_id,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
