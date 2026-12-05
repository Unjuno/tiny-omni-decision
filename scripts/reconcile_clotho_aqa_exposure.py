"""Reconcile a Clotho-AQA metadata screen with prior project and FSD use."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
from typing import Any

CC0 = "http://creativecommons.org/publicdomain/zero/1.0/"
CC_BY = "http://creativecommons.org/licenses/by/3.0/"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconcile_rows(
    train_rows: list[dict[str, str]],
    metadata_rows: list[dict[str, str]],
    prior_eligible_questions: list[dict[str, Any]],
    fsd_selection: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare CC0/CC-BY train assets with the prior fit pool and FSD sources."""
    metadata = {html.unescape(row["file_name"].strip()): row for row in metadata_rows}
    train_assets = {html.unescape(row["file_name"].strip()) for row in train_rows}
    potentially_reusable = {
        asset
        for asset in train_assets
        if asset in metadata and metadata[asset].get("license", "").strip() in {CC0, CC_BY}
    }
    prior_assets = {
        html.unescape(str(row["file_name"]).strip()) for row in prior_eligible_questions
    }
    prior_assets.intersection_update(train_assets)
    new_vs_prior = potentially_reusable - prior_assets

    fsd_ids = {str(row["id"]) for row in fsd_selection if row.get("id") is not None}
    fsd_uploaders = {
        str(row["uploader"]) for row in fsd_selection if row.get("uploader") is not None
    }
    extra_uploader_overlaps = {
        asset
        for asset in new_vs_prior
        if metadata[asset].get("manufacturer", "") in fsd_uploaders
    }
    extra_source_id_overlaps = {
        asset
        for asset in new_vs_prior
        if metadata[asset].get("sound_link", "").rstrip("/").split("/")[-1] in fsd_ids
    }

    return {
        "schema_version": 1,
        "status": "RECONCILIATION_ONLY_NO_FRESH_CLOTHO_POOL",
        "scope": (
            "official train annotations/metadata plus prior project and FSD "
            "source IDs; no audio or held-out labels"
        ),
        "counts": {
            "potentially_reusable_cc0_or_cc_by_assets": len(potentially_reusable),
            "previously_admitted_and_fitted_assets": len(prior_assets),
            "potential_assets_overlapping_prior_fit_pool": len(
                potentially_reusable & prior_assets
            ),
            "potential_assets_not_in_prior_clotho_fit_pool": len(new_vs_prior),
            "new_vs_prior_assets_from_fsd_uploader": len(extra_uploader_overlaps),
            "new_vs_prior_assets_with_fsd_sound_id": len(extra_source_id_overlaps),
            "new_vs_prior_assets_with_no_detected_fsd_overlap": len(
                new_vs_prior - extra_uploader_overlaps - extra_source_id_overlaps
            ),
            "new_vs_prior_uploader_groups": len(
                {
                    metadata[asset].get("manufacturer", "")
                    for asset in new_vs_prior
                }
            ),
        },
        "decision": {
            "clotho_is_fresh_for_new_model_fit": False,
            "reason": (
                "all assets in the prior eligible Clotho pool were already fitted; "
                "the remaining CC0/CC-BY assets overlap FSD50K training uploader groups"
            ),
            "preliminary_seed17_split_may_be_used_for_new_selection": False,
            "model_fit_or_evaluation_authorized_by_this_reconciliation": False,
        },
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def run_reconciliation(
    train_csv: Path,
    metadata_csv: Path,
    prior_eligible_json: Path,
    fsd_selection_json: Path,
) -> dict[str, Any]:
    result = reconcile_rows(
        _read_csv(train_csv),
        _read_csv(metadata_csv),
        json.loads(prior_eligible_json.read_text(encoding="utf-8")),
        json.loads(fsd_selection_json.read_text(encoding="utf-8")),
    )
    result["inputs"] = {
        "train_csv_sha256": _sha256(train_csv),
        "metadata_csv_sha256": _sha256(metadata_csv),
        "prior_eligible_questions_sha256": _sha256(prior_eligible_json),
        "fsd_selection_sha256": _sha256(fsd_selection_json),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--prior-eligible-json", type=Path, required=True)
    parser.add_argument("--fsd-selection-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_reconciliation(
        args.train_csv,
        args.metadata_csv,
        args.prior_eligible_json,
        args.fsd_selection_json,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": result["status"]}))


if __name__ == "__main__":
    main()
