"""Audit novel LibriSpeech source groups remaining after prior exposure."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_librispeech_other500_group_support import (
    BASELINE_SUBSETS,
    EXPECTED_CHAPTERS_SHA256,
    KEY_FIELDS,
    TARGET_SUBSET,
    audit_records,
    parse_chapters,
    select_independent_groups,
)

PINNED_SELECTED_ROWS_SHA256 = "c7ceed9f7214ddd3711abe73f01f9088812f9b1d4fbaae29c699cb3999295371"
PINNED_GROUP_SUPPORT_SHA256 = "5d9f3f590bb6f02b0d3ae81a76d9955b3c4b5914bfa31a949eaed85af35bd2f4"
EXPECTED_SELECTED_ORDER_SHA256 = "d1be6afc9b3b6eaa9f111ca48b898d89c8cc4b0581550aa2e5c30d4ccb0df199"
TRAIN_ONLY_BASELINE = {"train-clean-100", "train-clean-360"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _chapter_id_list_sha256(rows: list[dict[str, str]]) -> str:
    payload = "\n".join(sorted(row["chapter_id"] for row in rows)) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def residual_candidates(
    records: list[dict[str, str]],
    selected_rows: list[dict[str, str]],
    baseline_subsets: set[str],
) -> list[dict[str, str]]:
    """Return target-subset rows disjoint on every identity key from prior use."""
    selected_ids = [row.get("chapter_id") for row in selected_rows]
    if any(not isinstance(chapter_id, str) or not chapter_id for chapter_id in selected_ids):
        raise ValueError("selected rows require nonempty chapter IDs")
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("selected chapter IDs must be unique")
    if any(row.get("subset") != TARGET_SUBSET for row in selected_rows):
        raise ValueError("selected rows must come from train-other-500")

    used_rows = [row for row in records if row["subset"] in baseline_subsets] + selected_rows
    used_keys = {key: {row[key] for row in used_rows} for key in KEY_FIELDS}
    selected_set = set(selected_ids)
    return [
        row
        for row in records
        if row["subset"] == TARGET_SUBSET
        and row["chapter_id"] not in selected_set
        and all(row[key] not in used_keys[key] for key in KEY_FIELDS)
    ]


def audit_residual_support(
    records: list[dict[str, str]], selected_rows: list[dict[str, str]]
) -> dict[str, Any]:
    if not records:
        raise ValueError("chapter metadata is empty")
    regenerated = audit_records(records)
    regenerated_rows = regenerated["selected_candidate_rows"]
    if regenerated_rows != selected_rows:
        raise ValueError("pinned selected rows do not reproduce from chapter metadata")
    if regenerated["selected_chapter_order_sha256"] != EXPECTED_SELECTED_ORDER_SHA256:
        raise ValueError("selected chapter order hash does not match the frozen receipt")

    official_residual = residual_candidates(records, selected_rows, BASELINE_SUBSETS)
    train_only_residual = residual_candidates(records, selected_rows, TRAIN_ONLY_BASELINE)
    weaker_independent = select_independent_groups(train_only_residual)
    all_candidate_rows = [row for row in records if row["subset"] == TARGET_SUBSET]

    return {
        "schema_version": 1,
        "id": "librispeech-other500-residual-group-support-20261210",
        "status": "NO_REMAINING_GROUPS_AFTER_PRIOR_EXPOSURE",
        "source": {
            "chapters_sha256": EXPECTED_CHAPTERS_SHA256,
            "selected_candidate_rows_sha256": PINNED_SELECTED_ROWS_SHA256,
            "group_support_receipt_sha256": PINNED_GROUP_SUPPORT_SHA256,
            "selected_chapter_order_sha256": EXPECTED_SELECTED_ORDER_SHA256,
        },
        "method": {
            "candidate_subset": TARGET_SUBSET,
            "identity_keys": list(KEY_FIELDS),
            "official_quarantined_subsets": sorted(BASELINE_SUBSETS),
            "previously_selected_chapters_included_in_quarantine": len(selected_rows),
            "rule": (
                "exclude a candidate if any reader, project, book, or normalized title key "
                "was previously used"
            ),
            "selection_reproduction": (
                "regenerated seed-17 selected 359 rows must exactly equal the frozen external list"
            ),
        },
        "inventory": {
            "train_other_500_chapters": len(all_candidate_rows),
            "previously_selected_candidate_chapters": len(selected_rows),
        },
        "results": {
            "official_baseline_plus_previous_selection": {
                "remaining_chapters": len(official_residual),
                "remaining_independent_groups": len(select_independent_groups(official_residual)),
                "sorted_chapter_ids_sha256": _chapter_id_list_sha256(official_residual),
                "unique_identity_keys": {
                    key: len({row[key] for row in official_residual}) for key in KEY_FIELDS
                },
            },
            "clean_train_only_sensitivity_omitting_exposed_dev_subsets": {
                "remaining_chapters": len(train_only_residual),
                "remaining_independent_groups": len(weaker_independent),
                "sorted_chapter_ids_sha256": _chapter_id_list_sha256(train_only_residual),
                "unique_identity_keys": {
                    key: len({row[key] for row in train_only_residual}) for key in KEY_FIELDS
                },
            },
        },
        "scope": {
            "chapter_metadata_only": True,
            "transcripts_or_audio_read": False,
            "evaluation_examples_reopened": False,
            "model_or_predictions_loaded": False,
            "training_or_model_selection": False,
            "sealed_audit_accessed": False,
            "gpu_or_paid_compute_used": False,
        },
        "interpretation_limit": (
            "The official source-clean selection has no further chapters disjoint from the "
            "existing exposed cohorts on all four metadata keys. This does not invalidate old "
            "scores or establish general audio limits; new evaluation needs a different source "
            "or new independently documented groups."
        ),
    }


def run_audit(
    chapters_path: Path, selected_rows_path: Path, group_support_path: Path
) -> dict[str, Any]:
    if sha256_file(chapters_path) != EXPECTED_CHAPTERS_SHA256:
        raise ValueError("pinned CHAPTERS.TXT SHA-256 mismatch")
    if sha256_file(selected_rows_path) != PINNED_SELECTED_ROWS_SHA256:
        raise ValueError("pinned selected-candidate rows SHA-256 mismatch")
    if sha256_file(group_support_path) != PINNED_GROUP_SUPPORT_SHA256:
        raise ValueError("pinned group-support receipt SHA-256 mismatch")
    records = parse_chapters(chapters_path.read_text(encoding="utf-8").splitlines())
    selected_rows = json.loads(selected_rows_path.read_text(encoding="utf-8"))
    support_receipt = json.loads(group_support_path.read_text(encoding="utf-8"))
    if support_receipt.get("results", {}).get("selected_chapter_order_sha256") != (
        EXPECTED_SELECTED_ORDER_SHA256
    ):
        raise ValueError("group-support receipt has an unexpected selected-order hash")
    return audit_residual_support(records, selected_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapters", type=Path, required=True)
    parser.add_argument("--selected-rows", type=Path, required=True)
    parser.add_argument("--group-support", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("output path must be new; prior artifacts are preserved")
    result = run_audit(args.chapters, args.selected_rows, args.group_support)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()
