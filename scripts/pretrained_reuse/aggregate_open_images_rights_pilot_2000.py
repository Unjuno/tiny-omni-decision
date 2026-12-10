"""Validate and aggregate two disjoint Open Images Flickr-page rights samples."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

PINNED = {
    "full_sample": "a592fdeda44d59be947fa2df4f9c791c6920f4e99913a47f95b7bd4de1099ff1",
    "first_sample": "aca63feb72037d361b9a33605bac0c2a0f779fc3725168351cdffb8c108344bd",
    "first_results": "0e6f317c32c085bdbfcbf0d38ff857149517065eb041b4a4ba8ee997471350b2",
    "second_sample": "57ccdfd7b1f27de722dd1a7c5dec1aa465a929823a47b9257eb9354cef70582b",
    "second_results": "683a76035d6bf0f7c0f6eb206338cc192015c62cb7761af5f00dfe97f4e00835",
}
_EXPECTED_PAGE_RESULT = {
    "page_shows_cc_by_2",
    "page_shows_different_cc_license",
    "unavailable_landing_page",
    "no_machine_readable_cc_license_found",
    "unverified_fetch_error",
}


def _read(path: Path) -> tuple[Any, str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _ids(rows: list[dict[str, Any]], key: str) -> list[str]:
    values = [row.get(key) for row in rows]
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"rows require nonempty {key}")
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {key}")
    return values


def _page_results(rows: list[dict[str, Any]], *, id_key: str) -> list[dict[str, Any]]:
    if any(row.get("result") not in _EXPECTED_PAGE_RESULT for row in rows):
        raise ValueError("unexpected or missing page result category")
    if any(not isinstance(row.get(id_key), str) or not row[id_key] for row in rows):
        raise ValueError(f"results require nonempty {id_key}")
    if len({row[id_key] for row in rows}) != len(rows):
        raise ValueError(f"duplicate result {id_key}")
    return rows


def aggregate(
    full_sample: dict[str, Any],
    first_sample: dict[str, Any],
    first_summary: dict[str, Any],
    second_sample: dict[str, Any],
    second_result: dict[str, Any],
) -> dict[str, Any]:
    samples = (full_sample, first_sample, second_sample)
    if any(sample.get("media_downloaded") is not False for sample in samples):
        raise ValueError("every sample must explicitly attest that media was not downloaded")
    if full_sample.get("seed") != 17 or full_sample.get("sample_size") != 2000:
        raise ValueError("expected the frozen seed-17 2000-row sample")
    full_rows = full_sample.get("records")
    first_rows = first_sample.get("records")
    second_rows = second_sample.get("records")
    if not all(isinstance(rows, list) for rows in (full_rows, first_rows, second_rows)):
        raise ValueError("sample records must be lists")
    if len(full_rows) != 2000 or len(first_rows) != 1000 or len(second_rows) != 1000:
        raise ValueError("expected exactly 2000 total rows split into two 1000-row samples")
    _ids(full_rows, "ImageID")
    if full_rows[:1000] != first_rows or full_rows[1000:] != second_rows:
        raise ValueError("the two frozen samples must exactly reproduce the full sample order")
    profiles = _ids(full_rows, "AuthorProfileURL")

    first_rows_by_id = {row["ImageID"]: row for row in first_rows}
    first_results = _page_results(first_summary.get("results", []), id_key="ImageID")
    if len(first_results) != 1000 or {row["ImageID"] for row in first_results} != set(
        first_rows_by_id
    ):
        raise ValueError("first rights results do not cover the first 1000 images")
    if first_summary.get("media_downloaded") is not False or first_summary.get("fit_admitted"):
        raise ValueError("the first result must remain metadata-only and not admitted")

    second_results = second_result.get("results", [])
    if second_result.get("media_downloaded") is not False:
        raise ValueError("the second result must explicitly attest that media was not downloaded")
    if second_result.get("sample_input", {}).get("sha256") != PINNED["second_sample"]:
        raise ValueError("second result does not reference the pinned tail sample")
    second_results = _page_results(second_results, id_key="ImageID")
    if len(second_results) != 1000 or {row["ImageID"] for row in second_results} != {
        row["ImageID"] for row in second_rows
    }:
        raise ValueError("second rights results do not cover the last 1000 images")

    counts = Counter(row["result"] for row in [*first_results, *second_results])
    license_counts = Counter(
        license_id.lower()
        for row in [*first_results, *second_results]
        for license_id in row.get("page_cc_license_ids", [])
    )
    return {
        "schema_version": 1,
        "id": "open-images-train-rights-pilot-2000-20261210",
        "status": "RIGHTS_REVIEW_OPEN_NOT_ADMITTED_FOR_FITTING",
        "selection": {
            "seed": 17,
            "sample_size": 2000,
            "unique_image_ids": 2000,
            "unique_author_profiles": len(profiles),
            "first_1000_sample_sha256": PINNED["first_sample"],
            "first_1000_results_sha256": PINNED["first_results"],
            "last_1000_sample_sha256": PINNED["second_sample"],
            "last_1000_results_sha256": PINNED["second_results"],
            "full_sample_sha256": PINNED["full_sample"],
        },
        "page_results": dict(sorted(counts.items())),
        "current_page_license_ids": dict(sorted(license_counts.items())),
        "current_page_cc_by_2_fraction": counts["page_shows_cc_by_2"] / 2000,
        "row_level_urls_or_identifiers_committed": False,
        "media_downloaded": False,
        "gpu_used": False,
        "model_loaded": False,
        "fit_admitted": False,
        "limitations": [
            "the deterministic hash-ranked 2000-row pilot is not a population-rate estimate",
            (
                "a current visible Flickr page license does not establish the license at dataset "
                "collection time, uploader authority, privacy/publicity rights, or model-training "
                "permission"
            ),
            "unavailable or unparseable pages remain unknown and are not treated as cleared",
            (
                "per-item license visibility does not resolve Open Images verified-label support "
                "or group-independent quality"
            ),
        ],
    }


def aggregate_files(
    full_sample_path: Path,
    first_sample_path: Path,
    first_summary_path: Path,
    second_sample_path: Path,
    second_result_path: Path,
) -> dict[str, Any]:
    paths = {
        "full_sample": full_sample_path,
        "first_sample": first_sample_path,
        "first_results": first_summary_path,
        "second_sample": second_sample_path,
        "second_results": second_result_path,
    }
    loaded = {}
    for name, path in paths.items():
        value, digest = _read(path)
        if digest != PINNED[name]:
            raise ValueError(f"pinned input hash mismatch: {name}")
        loaded[name] = value
    return aggregate(
        loaded["full_sample"],
        loaded["first_sample"],
        loaded["first_results"],
        loaded["second_sample"],
        loaded["second_results"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-sample", type=Path, required=True)
    parser.add_argument("--first-sample", type=Path, required=True)
    parser.add_argument("--first-results", type=Path, required=True)
    parser.add_argument("--second-sample", type=Path, required=True)
    parser.add_argument("--second-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("output path must be new; prior artifacts are preserved")
    result = aggregate_files(
        args.full_sample,
        args.first_sample,
        args.first_results,
        args.second_sample,
        args.second_results,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["page_results"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
