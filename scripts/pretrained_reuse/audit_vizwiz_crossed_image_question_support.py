"""Check if frozen VizWiz TRAIN has exact crossed image/question labels."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.audit_vizwiz_train_annotations import normalize_text

PINNED_TRAIN_JSONL_SHA256 = "7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738"
PINNED_IDENTITY_MAP_SHA256 = "feda6851aae8fd061803ec1f32476d3a5c58bb9cc96b6e2a295061208b993dba"
PINNED_PUBLISHER_TRAIN_SHA256 = "f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351"
SUPPORT_THRESHOLDS = (0, 6, 8)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _row_vote_support(row: dict[str, Any]) -> tuple[int, int]:
    target = row.get("answerable")
    answers = row.get("answers")
    if target not in (0, 1) or not isinstance(answers, list) or len(answers) != 10:
        raise ValueError("each TRAIN row must have a binary label and ten votes")
    if any(not isinstance(answer, dict) for answer in answers):
        raise ValueError("malformed crowd answer record")
    unanswerable_votes = sum(
        normalize_text(answer.get("answer", "")) == "unanswerable" for answer in answers
    )
    target_support = unanswerable_votes if target == 0 else 10 - unanswerable_votes
    return int(target), int(target_support)


def _count_checkerboards(
    question_cells: dict[str, dict[str, int]],
) -> int:
    """Count label-XOR 2x2 grids over exact media and normalized questions."""
    pair_orientations: dict[tuple[str, str], dict[int, set[str]]] = defaultdict(
        lambda: {0: set(), 1: set()}
    )
    for question, media_labels in question_cells.items():
        media_ids = sorted(media_labels)
        for media_a, media_b in itertools.combinations(media_ids, 2):
            label_a = media_labels[media_a]
            if label_a != media_labels[media_b]:
                pair_orientations[(media_a, media_b)][label_a].add(question)
    return sum(
        len(orientations[0]) * len(orientations[1]) for orientations in pair_orientations.values()
    )


def summarize_crossed_support(
    rows: list[dict[str, Any]], image_id_to_sha256: dict[str, str]
) -> dict[str, Any]:
    """Summarize exact-image/question target support without emitting row data."""
    if not rows:
        raise ValueError("TRAIN split is empty")
    if not image_id_to_sha256:
        raise ValueError("image identity map is empty")

    parsed: list[tuple[str, str, int, int]] = []
    missing_identity = 0
    for row in rows:
        image_id = row.get("image")
        question = row.get("question")
        if not isinstance(image_id, str) or not image_id:
            raise ValueError("TRAIN row is missing an image reference")
        if not isinstance(question, str) or not question:
            raise ValueError("TRAIN row is missing a question")
        media_hash = image_id_to_sha256.get(image_id)
        if not isinstance(media_hash, str) or len(media_hash) != 64:
            missing_identity += 1
            continue
        label, vote_support = _row_vote_support(row)
        parsed.append((normalize_text(question), media_hash, label, vote_support))
    if missing_identity:
        raise ValueError(f"{missing_identity} TRAIN rows lack exact media identity")

    by_threshold: dict[str, dict[str, Any]] = {}
    for threshold in SUPPORT_THRESHOLDS:
        cells: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
        for question, media_hash, label, support in parsed:
            if support >= threshold:
                cells[(question, media_hash)].append((label, support))

        conflict_cells = sum(
            len({label for label, _ in cell_rows}) > 1 for cell_rows in cells.values()
        )
        stable_cells = {
            (question, media_hash): rows_in_cell[0][0]
            for (question, media_hash), rows_in_cell in cells.items()
            if len({label for label, _ in rows_in_cell}) == 1
        }
        question_cells: dict[str, dict[str, int]] = defaultdict(dict)
        image_questions: dict[str, dict[str, int]] = defaultdict(dict)
        for (question, media_hash), label in stable_cells.items():
            question_cells[question][media_hash] = label
            image_questions[media_hash][question] = label

        question_groups_with_image_label_variation = sum(
            len(set(media_labels.values())) == 2 for media_labels in question_cells.values()
        )
        images_with_question_label_variation = sum(
            len(set(question_labels.values())) == 2 for question_labels in image_questions.values()
        )
        by_threshold[str(threshold)] = {
            "publisher_target_support_min_votes": threshold,
            "eligible_rows": sum(len(value) for value in cells.values()),
            "exact_image_normalized_question_cells": len(cells),
            "cells_with_conflicting_publisher_labels": conflict_cells,
            "stable_cells": len(stable_cells),
            "normalized_question_groups_with_both_labels_across_exact_images": (
                question_groups_with_image_label_variation
            ),
            "exact_images_with_both_labels_across_questions": (
                images_with_question_label_variation
            ),
            "fully_observed_exact_image_question_checkerboards": _count_checkerboards(
                question_cells
            ),
        }

    return {
        "schema_version": 1,
        "id": "vizwiz-train-crossed-image-question-support-20261210",
        "status": "TRAIN_ONLY_TASK_SUPPORT_DIAGNOSTIC",
        "rows": len(rows),
        "unique_normalized_questions": len({row[0] for row in parsed}),
        "unique_exact_media_hashes": len({row[1] for row in parsed}),
        "support_thresholds": by_threshold,
        "method": {
            "question_normalization": "NFKC, casefold, whitespace collapse, trim",
            "media_identity": "exact JPEG SHA-256 from the frozen train identity map",
            "checkerboard_rule": (
                "For two questions and two exact media hashes, all four cells must be observed "
                "with unambiguous labels and opposite labels on both rows and columns."
            ),
            "crowd_threshold": (
                "minimum count among ten votes agreeing with the publisher's binary target; "
                "zero includes all rows"
            ),
        },
        "scope": {
            "internal_train_split_only": True,
            "publisher_validation_test_or_sealed_audit_labels_loaded": False,
            "image_pixels_or_model_predictions_loaded": False,
            "training_or_model_selection": False,
            "labels_or_rows_changed": False,
            "raw_questions_ids_or_media_hashes_emitted": False,
        },
        "interpretation_limit": (
            "No observed checkerboard means this exact crossed task contract lacks support in this "
            "frozen TRAIN split. It does not show that the image is irrelevant to answerability, "
            "or that other naturally labeled multimodal tasks lack support."
        ),
    }


def load_pinned_inputs(
    train_path: Path, identity_path: Path
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if train_path.name != "train.jsonl":
        raise ValueError("only the frozen internal train.jsonl split is accepted")
    if _sha256(train_path) != PINNED_TRAIN_JSONL_SHA256:
        raise ValueError("TRAIN split SHA-256 does not match the frozen source")
    if _sha256(identity_path) != PINNED_IDENTITY_MAP_SHA256:
        raise ValueError("identity map SHA-256 does not match the frozen source")

    rows = [
        json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line
    ]
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if identity.get("annotation_train_json_sha256") != PINNED_PUBLISHER_TRAIN_SHA256:
        raise ValueError("identity map points to an unexpected publisher TRAIN source")
    image_id_to_sha256 = identity.get("image_id_to_sha256")
    if not isinstance(image_id_to_sha256, dict):
        raise ValueError("identity map has an unexpected schema")
    return rows, image_id_to_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--identity-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, identities = load_pinned_inputs(args.train_jsonl, args.identity_map)
    result = summarize_crossed_support(rows, identities)
    result["inputs"] = {
        "train_jsonl_sha256": PINNED_TRAIN_JSONL_SHA256,
        "image_identity_map_sha256": PINNED_IDENTITY_MAP_SHA256,
        "publisher_train_json_sha256": PINNED_PUBLISHER_TRAIN_SHA256,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
