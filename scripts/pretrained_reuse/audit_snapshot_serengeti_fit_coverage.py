"""Compare a frozen Snapshot fit cohort with eligible TRAIN label support only."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

COHORT_SHA256 = "b82c49ba9027fefa6118f3c63c35793ada36bb84745067bc0d5f1ab2dd806e3f"
TRAIN_SUPPORT_SHA256 = "F2FF7FB6A886CF834D30549B04B01E080ECDE144EF36CF4AF8D6D1A577EA5684"
COUNT_BINS = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11-50", "51+")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_fit_coverage(cohort: dict[str, Any], train_support: dict[str, Any]) -> dict[str, Any]:
    """Report the fit cohort's sampling fraction and count-bin distribution."""
    fit = cohort["folds"]["fit"]
    queries = fit["queries"]
    count_queries = [query for query in queries if query["task"] == "count"]
    selected_species = set(cohort["selected_species_from_fit_sites_only"])
    selected_bins = Counter(query["target"] for query in count_queries)
    selected_by_species_bin = Counter(
        (query["species"], query["target"]) for query in count_queries
    )
    available_bins = Counter()
    available_by_species_bin = Counter()
    available_rows_by_species: Counter[str] = Counter()
    available_rows = 0
    for key, support in train_support["species_count_bin_support"].items():
        species, count_bin = key.split("|", 1)
        if species not in selected_species:
            continue
        rows = int(support["lila_count_agrees"])
        available_rows += rows
        available_rows_by_species[species] += rows
        available_bins[count_bin] += rows
        available_by_species_bin[(species, count_bin)] += rows

    if not count_queries or not available_rows:
        raise ValueError("fit count cohort or eligible TRAIN support is empty")
    fit_events = int(fit.get("unique_events", fit.get("unique_event_count", 0)))
    eligible_events = int(
        train_support.get("eligibility", {}).get(
            "eligible_events", train_support.get("eligible_train_events", 0)
        )
    )
    if fit_events > eligible_events or len(count_queries) > available_rows:
        raise ValueError("selected fit coverage exceeds eligible TRAIN support")

    by_bin = {}
    for count_bin in COUNT_BINS:
        selected = selected_bins[count_bin]
        available = available_bins[count_bin]
        by_bin[count_bin] = {
            "selected_count_queries": selected,
            "eligible_cross_file_agreed_train_rows_in_selected_species": available,
            "selected_share_of_cohort": selected / len(count_queries),
            "eligible_share_of_selected_species_train_rows": available / available_rows,
            "coverage_of_available_rows": selected / available if available else None,
        }

    by_species_and_bin = {}
    for species in sorted(selected_species):
        selected_species_total = sum(
            selected_by_species_bin[(species, count_bin)] for count_bin in COUNT_BINS
        )
        available_species_total = available_rows_by_species[species]
        by_species_and_bin[species] = {
            count_bin: {
                "selected_count_queries": selected_by_species_bin[(species, count_bin)],
                "eligible_cross_file_agreed_train_rows": available_by_species_bin[
                    (species, count_bin)
                ],
                "selected_share_within_species": (
                    selected_by_species_bin[(species, count_bin)] / selected_species_total
                ),
                "eligible_share_within_species": (
                    available_by_species_bin[(species, count_bin)] / available_species_total
                ),
            }
            for count_bin in COUNT_BINS
        }

    return {
        "status": "TRAIN_ONLY_COHORT_COVERAGE_DIAGNOSTIC_NOT_QUALITY_ESTIMATE",
        "scope": {
            "publisher_validation_labels_used": False,
            "sealed_audit_used": False,
            "media_opened": False,
            "model_predictions_used": False,
            "weights_or_training_changed": False,
            "selected_species": sorted(selected_species),
            "source_species_total": len(train_support["species_support"]),
        },
        "event_coverage": {
            "fit_unique_events": fit_events,
            "eligible_train_events": eligible_events,
            "fraction": fit_events / eligible_events,
        },
        "count_query_coverage": {
            "fit_count_queries": len(count_queries),
            "eligible_cross_file_agreed_train_rows_in_selected_species": available_rows,
            "fraction": len(count_queries) / available_rows,
            "by_species": {
                species: {
                    "selected_queries": sum(q["species"] == species for q in count_queries),
                    "eligible_cross_file_agreed_train_rows": available_rows_by_species[species],
                    "coverage_fraction": sum(q["species"] == species for q in count_queries)
                    / available_rows_by_species[species],
                }
                for species in sorted(selected_species)
            },
            "by_count_bin": by_bin,
            "by_species_and_count_bin": by_species_and_bin,
        },
        "limits": [
            (
                "Eligible support is an existing train-only metadata screen, not "
                "verified image availability or a gold-label count."
            ),
            (
                "The cohort was intentionally site/species balanced and is not a "
                "random sample of the eligible source."
            ),
            "Dryad/LILA agreement is cross-file consistency, not independent truth.",
            "Coverage ratios do not establish that adding examples will improve model quality.",
        ],
    }


def audit(
    cohort_path: Path,
    train_support_path: Path,
    output_path: Path,
    *,
    expected_cohort_sha256: str = COHORT_SHA256,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {output_path}")
    hashes = {
        "cohort_sha256": _sha256(cohort_path),
        "train_support_sha256": _sha256(train_support_path),
    }
    if hashes["cohort_sha256"] != expected_cohort_sha256.casefold():
        raise ValueError("pinned cohort hash mismatch")
    if hashes["train_support_sha256"].casefold() != TRAIN_SUPPORT_SHA256.casefold():
        raise ValueError("pinned train-support hash mismatch")
    result = summarize_fit_coverage(
        json.loads(cohort_path.read_text(encoding="utf-8")),
        json.loads(train_support_path.read_text(encoding="utf-8")),
    )
    result["input_sha256"] = hashes
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", default=COHORT_SHA256)
    parser.add_argument("--train-support", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(
                args.cohort,
                args.train_support,
                args.output,
                expected_cohort_sha256=args.cohort_sha256,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
