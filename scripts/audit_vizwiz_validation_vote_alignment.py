"""Compare fixed VizWiz train-derived development predictions to crowd votes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.audit_vizwiz_train_annotations import normalize_text

EXPECTED_VALIDATION_SHA256 = (
    "bccc5c4c92d322b6d4ee1bf56429a779e2b563b4a115979c913eb500049e414e"
)
EXPECTED_PREDICTIONS_SHA256 = (
    "392f94f9d041cbecc029a0c2a745e81197ca635440d5531f006ad9d21a493a7f"
)
EXPECTED_MANIFEST_SHA256 = (
    "86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f"
)
EXPECTED_ROWS = 5131
OPTIONS = ["unanswerable", "answerable"]
SUPPORT_BANDS = ((0, 4, "minority_or_weak"), (5, 5, "tie"), (6, 7, "moderate"), (8, 10, "strong"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_answer(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if count == 0:
        return {"rows": 0, "question_groups": 0}
    accuracy = sum(row["correct"] for row in rows) / count
    nll = -sum(
        math.log(max(row["p_target"], 1e-12)) for row in rows
    ) / count
    brier = 2 * sum((row["p_answerable"] - row["target"]) ** 2 for row in rows) / count
    soft_brier = sum(
        (row["p_answerable"] - row["crowd_answerable_fraction"]) ** 2
        for row in rows
    ) * 2 / count
    soft_cross_entropy = -sum(
        row["crowd_answerable_fraction"] * math.log(max(row["p_answerable"], 1e-12))
        + (1 - row["crowd_answerable_fraction"])
        * math.log(max(1 - row["p_answerable"], 1e-12))
        for row in rows
    ) / count
    return {
        "rows": count,
        "question_groups": len({row["question_group_sha256"] for row in rows}),
        "accuracy_vs_publisher_label": accuracy,
        "nll_vs_publisher_label": nll,
        "brier_vs_publisher_label": brier,
        "mean_predicted_answerable_probability": sum(
            row["p_answerable"] for row in rows
        ) / count,
        "mean_crowd_answerable_fraction": sum(
            row["crowd_answerable_fraction"] for row in rows
        ) / count,
        "soft_brier_vs_ten_vote_fraction": soft_brier,
        "soft_cross_entropy_vs_ten_vote_fraction": soft_cross_entropy,
    }


def analyze_vote_alignment(
    validation_rows: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> dict[str, Any]:
    """Summarize how errors relate to vote support; emit no row-level data."""
    if len(validation_rows) != len(predictions):
        raise ValueError("development rows and predictions must have equal length")

    by_answer_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_publisher_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_support: dict[str, list[dict[str, Any]]] = defaultdict(list)
    details: list[dict[str, Any]] = []
    support_counts = {name: 0 for _, _, name in SUPPORT_BANDS}
    publisher_support_counts = {"majority_support": 0, "tie": 0, "majority_conflict": 0}
    support_by_label: dict[str, dict[str, int]] = defaultdict(
        lambda: {"majority_support": 0, "tie": 0, "majority_conflict": 0}
    )

    for index, (row, prediction) in enumerate(zip(validation_rows, predictions, strict=True)):
        if prediction.get("row_index") != index:
            raise ValueError("prediction row order does not match frozen development rows")
        if prediction.get("condition") != "paired":
            raise ValueError("only the frozen paired-input prediction condition is accepted")
        if prediction.get("option_order") != OPTIONS:
            raise ValueError("unexpected prediction option order")
        target = row.get("answerable")
        if target not in (0, 1):
            raise ValueError("development row has an invalid publisher label")
        target_name = "answerable" if target else "unanswerable"
        if prediction.get("target") != target_name:
            raise ValueError("prediction target disagrees with the frozen development row")
        if not isinstance(prediction.get("image_asset_sha256"), str) or not isinstance(
            prediction.get("question_group_sha256"), str
        ):
            raise ValueError("prediction is missing source-group integrity hashes")
        question = row.get("question")
        if not isinstance(question, str):
            raise ValueError("development row is missing question text")
        expected_group_hash = hashlib.sha256(
            normalize_text(question).encode("utf-8")
        ).hexdigest()
        if prediction["question_group_sha256"] != expected_group_hash:
            raise ValueError("prediction question-group hash disagrees with development row")
        if not isinstance(row.get("answers"), list) or len(row["answers"]) != 10:
            raise ValueError("expected ten crowd answers for every development row")
        unanswerable_votes = sum(
            _normalize_answer(answer.get("answer", "")) == "unanswerable"
            for answer in row["answers"]
            if isinstance(answer, dict)
        )
        if any(not isinstance(answer, dict) for answer in row["answers"]):
            raise ValueError("invalid crowd answer record")

        probabilities = prediction.get("probabilities")
        if (
            not isinstance(probabilities, list)
            or len(probabilities) != 2
            or any(not isinstance(p, (int, float)) or not math.isfinite(p) for p in probabilities)
            or any(p < 0 or p > 1 for p in probabilities)
            or not math.isclose(sum(probabilities), 1.0, rel_tol=1e-5, abs_tol=1e-5)
        ):
            raise ValueError("invalid binary probabilities")

        support = unanswerable_votes if target == 0 else 10 - unanswerable_votes
        band = next(name for lower, upper, name in SUPPORT_BANDS if lower <= support <= upper)
        if support > 5:
            majority_relation = "majority_support"
        elif support == 5:
            majority_relation = "tie"
        else:
            majority_relation = "majority_conflict"
        publisher_support_counts[majority_relation] += 1
        support_by_label[target_name][majority_relation] += 1
        support_counts[band] += 1

        p_answerable = float(probabilities[1])
        p_target = float(probabilities[target])
        detail = {
            "answer_type": row.get("answer_type"),
            "question_group_sha256": prediction["question_group_sha256"],
            "target": target,
            "p_answerable": p_answerable,
            "p_target": p_target,
            "correct": int(probabilities[1] > probabilities[0]) == target,
            "crowd_answerable_fraction": 1 - unanswerable_votes / 10,
            "support_band": band,
        }
        by_answer_type[str(row.get("answer_type", "unknown"))].append(detail)
        by_publisher_label[target_name].append(detail)
        by_support[band].append(detail)
        details.append(detail)

    return {
        "schema_version": 1,
        "status": "POSTHOC_TRAIN_DERIVED_DEVELOPMENT_DATA_DIAGNOSTIC",
        "scope": {
            "publisher_train_only_source": True,
            "publisher_validation_or_test_loaded": False,
            "sealed_audit_loaded": False,
            "new_model_inference_or_fitting": False,
            "checkpoint_selection_or_tuning": False,
            "row_level_content_or_predictions_emitted": False,
        },
        "rows": len(details),
        "crowd_majority_relation_to_publisher_label": publisher_support_counts,
        "crowd_majority_relation_by_publisher_label": dict(sorted(support_by_label.items())),
        "vote_support_band_counts": support_counts,
        "overall": _metrics(details),
        "by_answer_type": {
            key: _metrics(values) for key, values in sorted(by_answer_type.items())
        },
        "by_publisher_label": {
            key: _metrics(values) for key, values in sorted(by_publisher_label.items())
        },
        "by_vote_support_band": {
            key: _metrics(values)
            for key, values in sorted(by_support.items())
        },
        "interpretation": (
            "Post-hoc, selection-exposed diagnostic. Crowd-vote alignment is not "
            "independent adjudication and these results must not select a model. "
            "Soft-vote metrics compare probabilities with ten crowd responses, "
            "not with the publisher's benchmark target."
        ),
    }


def audit_files(
    validation_path: Path, predictions_path: Path, manifest_path: Path
) -> dict[str, Any]:
    if validation_path.name != "validation.jsonl":
        raise ValueError("only the frozen internal validation.jsonl is accepted")
    validation_hash = _sha256(validation_path)
    predictions_hash = _sha256(predictions_path)
    manifest_hash = _sha256(manifest_path)
    if validation_hash != EXPECTED_VALIDATION_SHA256:
        raise ValueError("validation split SHA-256 does not match the frozen source")
    if predictions_hash != EXPECTED_PREDICTIONS_SHA256:
        raise ValueError("prediction SHA-256 does not match the frozen paired run")
    if manifest_hash != EXPECTED_MANIFEST_SHA256:
        raise ValueError("split manifest SHA-256 does not match the frozen source")
    if validation_path.stat().st_size <= 0:
        raise ValueError("internal development split is empty")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("source") != "VizWiz-VQA publisher train annotations only"
        or manifest.get("publisher_validation_or_test_annotations_loaded") is not False
        or manifest.get("publisher_test_annotations_used") is not False
        or manifest.get("publisher_train_records_used_exactly_once") is not True
    ):
        raise ValueError("split manifest does not prove train-only development provenance")
    validation_rows = _load_jsonl(validation_path)
    if len(validation_rows) != EXPECTED_ROWS:
        raise ValueError(f"expected exactly {EXPECTED_ROWS} frozen development rows")
    result = analyze_vote_alignment(validation_rows, _load_jsonl(predictions_path))
    result["input_sha256"] = {
        "internal_validation_from_publisher_train": validation_hash,
        "paired_predictions": predictions_hash,
        "split_manifest": manifest_hash,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit crowd-vote alignment of frozen VizWiz train-derived "
            "development predictions."
        )
    )
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_files(args.validation, args.predictions, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
