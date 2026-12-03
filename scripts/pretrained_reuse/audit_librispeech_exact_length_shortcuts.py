"""Audit label-position and length-only clues in exact-length LibriSpeech choices."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_librispeech_train_choice_bias import (
    WORD_RE,
    _expected_top_rule,
    normalize,
    sha256_file,
)

TRAIN_SHA256 = "e1c068a77d89f40b028954a3f5fc0bc340273a2cc1b011bd6b86d556c2a19164"
VALIDATION_SHA256 = "275216551a02203bc9159ebd2cc1046d7a0160203ee66c17f36ed6e6f146838c"


def audit_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("split must contain rows")
    seen: set[str] = set()
    statuses: Counter[str] = Counter()
    positions: Counter[int] = Counter()
    duplicates = 0
    target_mismatches = 0
    exact_word_mismatches = 0
    heuristic_totals = {
        f"{measure}_{rule}": 0.0
        for measure in ("words", "characters")
        for rule in ("shortest", "longest", "median")
    }
    for row in rows:
        sample_id = row.get("sample_id")
        index = row.get("target_index")
        options = row.get("options_by_condition", {}).get("exact_wordcount_hard")
        status = row.get("exact_wordcount_status")
        if (
            not isinstance(sample_id, str)
            or sample_id in seen
            or not isinstance(index, int)
            or not 0 <= index < 4
            or not isinstance(options, list)
            or len(options) != 4
            or status not in {"EXACT_WORDCOUNT", "LEGACY_HARD_FALLBACK"}
        ):
            raise ValueError("malformed or duplicate exact-length example")
        seen.add(sample_id)
        statuses[status] += 1
        positions[index] += 1
        if options[index] != row.get("target_text"):
            target_mismatches += 1
        normalized = [normalize(str(option)) for option in options]
        if len(set(normalized)) != 4:
            duplicates += 1
        word_counts = [len(WORD_RE.findall(str(option).upper())) for option in options]
        character_counts = [len(normalize(str(option))) for option in options]
        if status == "EXACT_WORDCOUNT" and len(set(word_counts)) != 1:
            exact_word_mismatches += 1
        for measure, scores in (("words", word_counts), ("characters", character_counts)):
            for rule in ("shortest", "longest", "median"):
                key = f"{measure}_{rule}"
                heuristic_totals[key] += _expected_top_rule(scores, index, rule)
    count = len(rows)
    return {
        "rows": count,
        "status_counts": dict(sorted(statuses.items())),
        "target_position_counts": dict(sorted(positions.items())),
        "duplicate_choice_rows": duplicates,
        "target_option_mismatch_rows": target_mismatches,
        "exact_status_wordcount_mismatch_rows": exact_word_mismatches,
        "length_only_expected_accuracy_uniform_tie_break": {
            key: value / count for key, value in heuristic_totals.items()
        },
        "target_position_majority_accuracy": max(positions.values()) / count,
    }


def audit_file(path: Path, *, expected_sha256: str, expected_rows: int) -> dict[str, Any]:
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError(f"task JSONL hash mismatch: {path}")
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(rows) != expected_rows:
        raise ValueError("task row count changed")
    return {"sha256": digest, **audit_split(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = {
        "scope": "fixed exact-wordcount candidate data only; metadata/text lengths, no audio/model",
        "sealed_audit_opened": False,
        "model_loaded_or_run": False,
        "train": audit_file(args.train, expected_sha256=TRAIN_SHA256, expected_rows=13_902),
        "validation": audit_file(
            args.validation, expected_sha256=VALIDATION_SHA256, expected_rows=3_467
        ),
        "interpretation_limit": (
            "Construction-only diagnostic; validation is exposed development data and was not "
            "used to alter candidate generation. Character-level heuristics may still exploit "
            "lexical/orthographic cues and are not acoustic baselines."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
