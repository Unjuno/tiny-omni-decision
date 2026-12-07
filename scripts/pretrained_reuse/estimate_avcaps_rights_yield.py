"""Estimate AVCaps item-rights yield under an explicit exchangeability assumption."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import comb
from pathlib import Path
from typing import Any


def hypergeometric_cdf(population: int, successes: int, sample_size: int, observed: int) -> float:
    """Return P[X <= observed] for a hypergeometric sample without replacement."""
    if population < 0 or sample_size < 0 or sample_size > population:
        raise ValueError("Require 0 <= sample_size <= population")
    if successes < 0 or successes > population:
        raise ValueError("successes must be between zero and population")
    if observed < 0:
        return 0.0

    denominator = comb(population, sample_size)
    lower = max(0, sample_size - (population - successes))
    upper = min(observed, successes, sample_size)
    if lower > upper:
        return 0.0
    numerator = sum(
        comb(successes, drawn) * comb(population - successes, sample_size - drawn)
        for drawn in range(lower, upper + 1)
    )
    return numerator / denominator


def one_sided_upper_count(
    population: int, sample_size: int, observed: int, alpha: float = 0.05
) -> int:
    """Invert the lower hypergeometric tail for an integer upper confidence bound."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")
    if not 0 <= observed <= sample_size <= population:
        raise ValueError("Require 0 <= observed <= sample_size <= population")

    upper_bound = 0
    for successes in range(population + 1):
        if hypergeometric_cdf(population, successes, sample_size, observed) < alpha:
            break
        upper_bound = successes
    return upper_bound


def estimate(manifest: dict[str, Any], alpha: float = 0.05) -> dict[str, Any]:
    sample = manifest["sample"]
    population = int(manifest["source"]["train_numeric_ids"])
    sample_size = len(sample)
    license_counts = manifest["results"]["licenses"]
    if sample_size != int(manifest["method"]["sample_n"]):
        raise ValueError("Sample rows do not match the frozen sample size")
    sample_ids = [row["id"] for row in sample]
    if len(set(sample_ids)) != sample_size:
        raise ValueError("Sample IDs must be unique")
    license_urls = {
        "cc_by_2_0": "https://creativecommons.org/licenses/by/2.0",
        "cc_by_sa_2_0": "https://creativecommons.org/licenses/by-sa/2.0",
        "cc_by_nd_2_0": "https://creativecommons.org/licenses/by-nd/2.0",
        "cc_by_nc_2_0": "https://creativecommons.org/licenses/by-nc/2.0",
        "cc_by_nc_nd_2_0": "https://creativecommons.org/licenses/by-nc-nd/2.0",
        "cc_by_nc_sa_2_0": "https://creativecommons.org/licenses/by-nc-sa/2.0",
    }
    actual_counts = {
        key: sum(
            row.get("license") == url and row.get("canonical_id_match") for row in sample
        )
        for key, url in license_urls.items()
    }
    actual_counts["unresolved"] = sum(
        not row.get("canonical_id_match") or row.get("license") is None for row in sample
    )
    if actual_counts != license_counts:
        raise ValueError("Per-row sample licenses do not match the frozen aggregate counts")
    scenarios = {
        "allowlisted_cc_by_only": int(license_counts["cc_by_2_0"]),
        "by_or_by_sa_displayed_separately": int(license_counts["cc_by_2_0"])
        + int(license_counts["cc_by_sa_2_0"]),
        "all_unresolved_assumed_allowlisted": int(license_counts["cc_by_2_0"])
        + int(license_counts["unresolved"]),
    }
    results = {}
    for scenario, observed in scenarios.items():
        results[scenario] = {
            "observed_in_sample": observed,
            "one_sided_upper_95_population_count": one_sided_upper_count(
                population, sample_size, observed, alpha
            ),
            "cdf_at_1000_eligible": hypergeometric_cdf(population, 1000, sample_size, observed),
        }
    return {
        "population": population,
        "sample_size": sample_size,
        "alpha": alpha,
        "assumption": (
            "The fixed hash-selected sample is treated as exchangeable with a simple "
            "random sample without replacement; this is not a design-based interval."
        ),
        "results": results,
        "limitations": [
            "The sample was hash-selected, not drawn by a recorded random-number design.",
            "The bound estimates page-route counts, not legal clearance or media rights.",
            "The bound is for item counts, not independent uploader/source groups.",
            "Unresolved rows are not rights evidence; that scenario is sensitivity only.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw_manifest = args.manifest.read_bytes()
    manifest = json.loads(raw_manifest)
    result = estimate(manifest)
    result["input_manifest"] = str(args.manifest)
    result["input_manifest_sha256"] = hashlib.sha256(raw_manifest).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
