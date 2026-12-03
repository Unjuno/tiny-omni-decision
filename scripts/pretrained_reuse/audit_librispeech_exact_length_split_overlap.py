"""Fail-closed identity/content overlap audit for the frozen LibriSpeech variant."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

EXPECTED_SHA256 = {
    "train.jsonl": "e1c068a77d89f40b028954a3f5fc0bc340273a2cc1b011bd6b86d556c2a19164",
    "validation.jsonl": "275216551a02203bc9159ebd2cc1046d7a0160203ee66c17f36ed6e6f146838c",
}
CONDITION = "exact_wordcount_hard"
IDENTITY_FIELDS = ("sample_id", "audio_asset_id", "speaker_id", "chapter_id")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError(f"empty JSONL: {path}")
    required = {
        *IDENTITY_FIELDS,
        "target_text",
        "options_by_condition",
        "distractor_ids_by_condition",
    }
    for index, row in enumerate(rows):
        missing = required.difference(row)
        if missing:
            raise ValueError(f"row {index} in {path.name} lacks {sorted(missing)}")
        options = row["options_by_condition"].get(CONDITION)
        donor_ids = row["distractor_ids_by_condition"].get(CONDITION)
        if not isinstance(options, list) or len(options) != 4:
            raise ValueError(f"row {index} has invalid {CONDITION} options")
        if not isinstance(donor_ids, list) or len(donor_ids) != 3:
            raise ValueError(f"row {index} has invalid {CONDITION} donor IDs")
    return rows


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def _values(rows: list[dict[str, Any]], field: str) -> set[str]:
    return {str(row[field]) for row in rows if row[field] not in (None, "")}


def _option_texts(rows: list[dict[str, Any]]) -> set[str]:
    return {
        _normalize(option)
        for row in rows
        for options in row["options_by_condition"].values()
        for option in options
        if option
    }


def audit(train_path: Path, validation_path: Path) -> dict[str, Any]:
    observed_hashes = {
        train_path.name: _sha256(train_path),
        validation_path.name: _sha256(validation_path),
    }
    if observed_hashes != EXPECTED_SHA256:
        raise ValueError(
            "frozen JSONL hash mismatch; refusing to audit changed inputs: "
            f"{observed_hashes}"
        )

    train = _load(train_path)
    validation = _load(validation_path)
    counts: dict[str, int] = {}
    for field in IDENTITY_FIELDS:
        counts[f"{field}_overlap"] = len(
            _values(train, field) & _values(validation, field)
        )

    train_targets = {_normalize(row["target_text"]) for row in train}
    validation_targets = {_normalize(row["target_text"]) for row in validation}
    train_options = _option_texts(train)
    validation_options = _option_texts(validation)
    counts["normalized_target_transcript_overlap"] = len(
        train_targets & validation_targets
    )
    counts["normalized_all_option_text_overlap"] = len(
        train_options & validation_options
    )
    counts["train_target_text_in_validation_options"] = len(
        train_targets & validation_options
    )
    counts["validation_target_text_in_train_options"] = len(
        validation_targets & train_options
    )

    train_donors = Counter(
        str(donor)
        for row in train
        for donor in row["distractor_ids_by_condition"][CONDITION]
    )
    validation_donors = Counter(
        str(donor)
        for row in validation
        for donor in row["distractor_ids_by_condition"][CONDITION]
    )
    counts["exact_hard_donor_id_overlap_between_splits"] = len(
        set(train_donors) & set(validation_donors)
    )
    counts["train_donor_ids_reused_more_than_once"] = sum(
        uses > 1 for uses in train_donors.values()
    )
    counts["train_max_donor_reuse"] = max(train_donors.values(), default=0)
    counts["validation_donor_ids_reused_more_than_once"] = sum(
        uses > 1 for uses in validation_donors.values()
    )
    counts["validation_max_donor_reuse"] = max(
        validation_donors.values(), default=0
    )

    leak_keys = [
        *(f"{field}_overlap" for field in IDENTITY_FIELDS),
        "normalized_target_transcript_overlap",
        "normalized_all_option_text_overlap",
        "exact_hard_donor_id_overlap_between_splits",
        "train_target_text_in_validation_options",
        "validation_target_text_in_train_options",
    ]
    leak_counts = {key: counts[key] for key in leak_keys}
    no_cross_split_leaks = all(value == 0 for value in leak_counts.values())
    return {
        "schema_version": 1,
        "audit_id": "librispeech-exact-length-split-overlap-20261203",
        "status": (
            "PASS_EXACT_ID_AND_NORMALIZED_TEXT_SPLIT_OVERLAP"
            if no_cross_split_leaks
            else "FAIL_CROSS_SPLIT_OVERLAP"
        ),
        "selection_status": "DEVELOPMENT_ONLY_VALIDATION_ALREADY_EXPOSED",
        "normalization": "NFKC, casefold, punctuation-to-space, whitespace collapse",
        "condition": CONDITION,
        "inputs": observed_hashes,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "cross_split_checks": leak_counts,
        "within_split_donor_reuse": {
            "train_donor_ids_reused_more_than_once": counts[
                "train_donor_ids_reused_more_than_once"
            ],
            "train_max_donor_reuse": counts["train_max_donor_reuse"],
            "validation_donor_ids_reused_more_than_once": counts[
                "validation_donor_ids_reused_more_than_once"
            ],
            "validation_max_donor_reuse": counts["validation_max_donor_reuse"],
        },
        "scope": {
            "audio_opened": False,
            "features_or_model_loaded": False,
            "sealed_audit_opened": False,
            "near_duplicate_semantic_or_acoustic_check": "NOT_PERFORMED",
            "donor_reuse_dependence": "PRESENT; see separate donor-component audit",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.train, args.validation)
    output = args.output_json.resolve()
    if output in {args.train.resolve(), args.validation.resolve()}:
        raise SystemExit("output must not overwrite a frozen input")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
