"""Validate and aggregate an incremental Open Images TRAIN rights pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _read(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _record_ids(sample: dict[str, Any]) -> list[str]:
    records = sample.get("records")
    if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
        raise ValueError("sample records must be a list of objects")
    ids = [row.get("ImageID") for row in records]
    if any(not isinstance(image_id, str) or not image_id for image_id in ids):
        raise ValueError("sample requires nonempty image IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image IDs in sample")
    return ids


def aggregate(
    cohort_path: Path,
    prior_sample_path: Path,
    prior_results_path: Path,
    incremental_sample_path: Path,
    incremental_results_path: Path,
) -> dict[str, Any]:
    cohort, cohort_hash = _read(cohort_path)
    prior_sample, prior_sample_hash = _read(prior_sample_path)
    prior_results, prior_results_hash = _read(prior_results_path)
    incremental_sample, incremental_sample_hash = _read(incremental_sample_path)
    incremental_results, incremental_results_hash = _read(incremental_results_path)

    if cohort.get("media_downloaded") is not False or any(
        value.get("media_downloaded") is not False
        for value in (prior_sample, prior_results, incremental_sample, incremental_results)
    ):
        raise ValueError("all inputs must explicitly attest that media was not downloaded")
    cohort_ids = _record_ids(cohort)
    prior_ids = _record_ids(prior_sample)
    incremental_ids = _record_ids(incremental_sample)
    if (
        cohort.get("seed") != 17
        or cohort.get("sample_size") != 100
        or len(cohort_ids) != 100
        or prior_sample.get("sample_size") != 20
        or prior_ids != cohort_ids[:20]
        or prior_sample.get("input", {}).get("sha256")
        != cohort.get("input", {}).get("sha256")
    ):
        raise ValueError("prior 20 must match the first 20 rows of the pinned seed-17 cohort")
    if (
        incremental_sample.get("seed") != 17
        or incremental_sample.get("sample_size") != 80
        or incremental_sample.get("selection_offset_zero_based") != 20
        or incremental_sample.get("parent_sample_sha256") != cohort_hash
        or incremental_ids != cohort_ids[20:]
        or incremental_sample.get("input", {}).get("sha256")
        != cohort.get("input", {}).get("sha256")
    ):
        raise ValueError("incremental 80 must match ranked positions 21-100")

    prior_sample_hash_in_results = prior_results.get("sample_input", {}).get("sha256")
    incremental_sample_hash_in_results = incremental_results.get("sample_input", {}).get(
        "sha256"
    )
    if prior_sample_hash_in_results != prior_sample_hash:
        raise ValueError("prior results do not match their frozen sample")
    if incremental_sample_hash_in_results != incremental_sample_hash:
        raise ValueError("incremental results do not match their frozen sample")
    results = prior_results.get("results", []) + incremental_results.get("results", [])
    result_ids = [row.get("ImageID") for row in results]
    if len(result_ids) != 100 or set(result_ids) != set(cohort_ids):
        raise ValueError("audited rows do not match the full 100-row cohort")

    counts = Counter(row.get("result") for row in results)
    return {
        "schema_version": 1,
        "id": "open-images-train-rights-pilot-100-20261208",
        "status": "RIGHTS_GATE_OPEN_NOT_ADMITTED_FOR_FITTING",
        "input_metadata_sha256": cohort.get("input", {}).get("sha256"),
        "selection": {
            "seed": 17,
            "sample_size": 100,
            "unique_uploader_groups": len(
                {row.get("AuthorProfileURL") for row in cohort["records"]}
            ),
            "selection_sample_sha256": cohort_hash,
            "prior_20_sample_sha256": prior_sample_hash,
            "prior_20_results_sha256": prior_results_hash,
            "incremental_80_sample_sha256": incremental_sample_hash,
            "incremental_80_results_sha256": incremental_results_hash,
        },
        "page_results": dict(sorted(counts.items())),
        "page_shows_cc_by_2_fraction": counts.get("page_shows_cc_by_2", 0) / 100,
        "row_level_urls_or_identifiers_committed": False,
        "media_downloaded": False,
        "gpu_used": False,
        "model_loaded": False,
        "fit_admitted": False,
        "limitations": [
            "This seed-17 minimum-hash pilot is not a population-rate estimate.",
            "A visible page license does not establish uploader ownership or "
            "privacy/publicity rights.",
            "No image pixels or labels were used to select the cohort.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-sample", type=Path, required=True)
    parser.add_argument("--prior-sample", type=Path, required=True)
    parser.add_argument("--prior-results", type=Path, required=True)
    parser.add_argument("--incremental-sample", type=Path, required=True)
    parser.add_argument("--incremental-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = aggregate(
        args.cohort_sample,
        args.prior_sample,
        args.prior_results,
        args.incremental_sample,
        args.incremental_results,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
