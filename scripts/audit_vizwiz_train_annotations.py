"""Audit only the VizWiz publisher training annotations and create a safe split receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_SEED = "vizwiz-train-question-group-seed17-v1"
SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.15, "source_holdout": 0.15}
ANSWER_TYPES = {"other", "yes/no", "number", "unanswerable"}
ANSWER_CONFIDENCE = {"yes", "maybe", "no"}
PINNED_TRAIN_SHA256 = "f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351"


def normalize_text(value: str) -> str:
    """Normalize question/answer text for grouping and duplicate checks."""
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", value).strip()


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def _ordered_ids_hash(image_ids: list[str]) -> str:
    payload = "\n".join(image_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _answerability_vote_summary(
    answerable: int, answers: list[dict[str, Any]]
) -> tuple[int, str]:
    """Summarize crowd agreement with the publisher binary label, without text."""
    unanswerable_votes = sum(
        normalize_text(answer["answer"]) == "unanswerable" for answer in answers
    )
    if unanswerable_votes == 5:
        agreement = "tie"
    elif (answerable == 0 and unanswerable_votes > 5) or (
        answerable == 1 and unanswerable_votes < 5
    ):
        agreement = "agree"
    else:
        agreement = "conflict"
    return unanswerable_votes, agreement


def _assign_question_groups(
    rows: list[dict[str, Any]], seed: str = DEFAULT_SEED
) -> tuple[dict[str, str], dict[str, int]]:
    """Assign groups to an audit split without labels, then balance train/val.

    Audit group selection uses only normalized question, seed, and group size.
    The largest question group is kept in train. Labels from non-audit rows
    are used only to balance train versus validation prevalence.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        question = normalize_text(row["question"])
        groups[question].append(row)

    if not groups:
        raise ValueError("training annotations contain no question groups")

    largest_question = min(
        groups,
        key=lambda question: (
            -len(groups[question]),
            _digest(f"{seed}\0largest\0{question}"),
        ),
    )
    total_rows = len(rows)
    audit_target = SPLIT_FRACTIONS["source_holdout"] * total_rows
    audit_questions: set[str] = set()
    audit_rows = 0
    audit_order = sorted(
        (question for question in groups if question != largest_question),
        key=lambda question: _digest(f"{seed}\0source_holdout\0{question}"),
    )
    for question in audit_order:
        group_size = len(groups[question])
        if abs(audit_rows + group_size - audit_target) < abs(audit_rows - audit_target):
            audit_questions.add(question)
            audit_rows += group_size

    if not audit_questions and audit_order:
        selected = min(
            audit_order,
            key=lambda question: (
                abs(len(groups[question]) - audit_target),
                _digest(f"{seed}\0source_holdout\0{question}"),
            ),
        )
        audit_questions.add(selected)
        audit_rows = len(groups[selected])

    train_validation = [
        question for question in groups if question not in audit_questions
    ]
    train_validation_rows = sum(len(groups[question]) for question in train_validation)
    train_fraction = SPLIT_FRACTIONS["train"] / (
        SPLIT_FRACTIONS["train"] + SPLIT_FRACTIONS["validation"]
    )
    validation_fraction = 1.0 - train_fraction
    target_rows = {
        "train": train_validation_rows * train_fraction,
        "validation": train_validation_rows * validation_fraction,
    }
    group_positive = {
        question: sum(row["answerable"] == 1 for row in groups[question])
        for question in train_validation
    }
    positive_total = sum(group_positive.values())
    negative_total = train_validation_rows - positive_total
    target_positive = {
        "train": positive_total * train_fraction,
        "validation": positive_total * validation_fraction,
    }
    target_negative = {
        "train": negative_total * train_fraction,
        "validation": negative_total * validation_fraction,
    }
    row_counts: Counter[str] = Counter()
    positive_counts: Counter[str] = Counter()
    assignments = {question: "source_holdout" for question in audit_questions}
    assignments[largest_question] = "train"
    row_counts["train"] = len(groups[largest_question])
    positive_counts["train"] = sum(
        row["answerable"] == 1 for row in groups[largest_question]
    )

    for question in sorted(
        (item for item in train_validation if item != largest_question),
        key=lambda item: (-len(groups[item]), _digest(f"{seed}\0train_val\0{item}")),
    ):
        size = len(groups[question])
        positives = group_positive[question]

        def cost(candidate: str, group_size: int = size, group_positive: int = positives) -> float:
            score = 0.0
            for split in ("train", "validation"):
                candidate_rows = row_counts[split] + (
                    group_size if split == candidate else 0
                )
                candidate_positive = positive_counts[split] + (
                    group_positive if split == candidate else 0
                )
                candidate_negative = candidate_rows - candidate_positive
                score += ((candidate_rows - target_rows[split]) / max(target_rows[split], 1)) ** 2
                score += (
                    (candidate_positive - target_positive[split])
                    / max(target_positive[split], 1)
                ) ** 2
                score += (
                    (candidate_negative - target_negative[split])
                    / max(target_negative[split], 1)
                ) ** 2
            return score

        selected = min(
            ("train", "validation"),
            key=lambda split: (cost(split), _digest(f"{seed}\0{split}\0{question}")),
        )
        assignments[question] = selected
        row_counts[selected] += size
        positive_counts[selected] += positives

    counts = dict(row_counts)
    counts["source_holdout"] = audit_rows
    return assignments, counts


def audit_train_annotations(rows: list[dict[str, Any]], source_sha256: str) -> dict[str, Any]:
    """Validate publisher-train rows and summarize without exposing raw text.

    The function never accepts validation or test annotations. Sealed-audit
    answer labels are not summarized or scored.
    """
    if not rows:
        raise ValueError("training annotations are empty")

    image_ids: list[str] = []
    question_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    answerable_counts: dict[str, Counter[int]] = {
        "train": Counter(),
        "validation": Counter(),
    }
    answer_type_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "validation": Counter(),
    }
    vote_confidence_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "validation": Counter(),
    }
    crowd_unanswerable_vote_counts: dict[str, Counter[int]] = {
        "train": Counter(),
        "validation": Counter(),
    }
    crowd_label_agreement: dict[str, Counter[str]] = {
        "train": Counter(),
        "validation": Counter(),
    }

    for index, row in enumerate(rows):
        required = {"image", "question"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"row {index} is missing required fields")

        image = row["image"]
        question = row["question"]
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"row {index} has an empty image reference")
        if not isinstance(question, str) or not normalize_text(question):
            raise ValueError(f"row {index} has an empty question")
        image_ids.append(image)
        question_groups[normalize_text(question)].append(row)

    if len(set(image_ids)) != len(image_ids):
        raise ValueError("publisher train rows contain duplicate image references")

    assignments, split_row_counts = _assign_question_groups(rows)
    split_ids: dict[str, list[str]] = {split: [] for split in SPLIT_FRACTIONS}
    split_question_counts: Counter[str] = Counter()
    split_largest_question_group: Counter[str] = Counter()

    for question, group_rows in question_groups.items():
        split = assignments[question]
        split_question_counts[split] += 1
        split_largest_question_group[split] = max(
            split_largest_question_group[split], len(group_rows)
        )
        for row in group_rows:
            split_ids[split].append(row["image"])
            if split in answerable_counts:
                answerable = row.get("answerable")
                answer_type = row.get("answer_type")
                answers = row.get("answers")
                if type(answerable) is not int or answerable not in (0, 1):
                    raise ValueError("non-audit rows must have a binary answerability label")
                if answer_type not in ANSWER_TYPES:
                    raise ValueError("non-audit rows have an unknown answer type")
                if (answer_type == "unanswerable") != (answerable == 0):
                    raise ValueError("non-audit answerability fields are inconsistent")
                if not isinstance(answers, list) or len(answers) != 10:
                    raise ValueError("non-audit rows must contain exactly ten human answers")
                for answer in answers:
                    if (
                        not isinstance(answer, dict)
                        or not isinstance(answer.get("answer"), str)
                        or answer.get("answer_confidence") not in ANSWER_CONFIDENCE
                    ):
                        raise ValueError("non-audit row contains a malformed human answer")
                answerable_counts[split][answerable] += 1
                answer_type_counts[split][answer_type] += 1
                unanswerable_votes, agreement = _answerability_vote_summary(
                    answerable, answers
                )
                crowd_unanswerable_vote_counts[split][unanswerable_votes] += 1
                crowd_label_agreement[split][agreement] += 1
                vote_confidence_counts[split].update(
                    answer["answer_confidence"] for answer in answers
                )

    assigned = set(assignments.values())
    if assigned != set(SPLIT_FRACTIONS):
        raise ValueError("question-group assignment did not populate every split")
    if sum(split_row_counts.values()) != len(rows):
        raise ValueError("question-group assignment lost or duplicated rows")

    # Grouping by normalized question implies zero normalized-question overlap.
    question_overlap = 0
    image_sets = {split: set(ids) for split, ids in split_ids.items()}
    split_pairs = (
        ("train", "validation"),
        ("train", "source_holdout"),
        ("validation", "source_holdout"),
    )
    media_overlap = sum(
        len(image_sets[left] & image_sets[right]) for left, right in split_pairs
    )
    if media_overlap:
        raise ValueError("image references overlap across splits")

    split_summary: dict[str, Any] = {}
    for split in SPLIT_FRACTIONS:
        summary: dict[str, Any] = {
            "rows": split_row_counts[split],
            "unique_images": len(image_sets[split]),
            "question_groups": split_question_counts[split],
            "largest_question_group_rows": split_largest_question_group[split],
            "ordered_image_ids_sha256": _ordered_ids_hash(split_ids[split]),
        }
        if split in answerable_counts:
            summary.update(
                {
                    "answerable_counts": {
                        str(label): answerable_counts[split][label]
                        for label in (0, 1)
                    },
                    "answer_type_counts": dict(sorted(answer_type_counts[split].items())),
                    "human_vote_confidence_counts": dict(
                        sorted(vote_confidence_counts[split].items())
                    ),
                    "crowd_unanswerable_vote_count_histogram": {
                        str(count): crowd_unanswerable_vote_counts[split][count]
                        for count in range(11)
                    },
                    "crowd_strict_majority_label_check": {
                        key: crowd_label_agreement[split][key]
                        for key in ("agree", "conflict", "tie")
                    },
                }
            )
        else:
            summary["labels_summarized"] = False
        split_summary[split] = summary

    repeated_question_groups = sum(len(group) > 1 for group in question_groups.values())
    return {
        "schema_version": 1,
        "source": "VizWiz-VQA publisher train annotations only",
        "source_train_json_sha256": source_sha256,
        "seed": DEFAULT_SEED,
        "split_policy": (
            "normalized-question-grouped 70/15/15; largest group fixed to train; "
            "seeded size-only audit holdout; label-stratified train/validation "
            "assignment at normalized-question-group level"
        ),
        "record_count": len(rows),
        "unique_image_references": len(set(image_ids)),
        "unique_normalized_questions": len(question_groups),
        "repeated_question_group_count": repeated_question_groups,
        "largest_question_group_rows": max(map(len, question_groups.values())),
        "validation_or_test_annotations_loaded": False,
        "split_integrity": {
            "normalized_question_overlap": question_overlap,
            "image_reference_overlap": media_overlap,
            "source_holdout_labels_in_current_receipt": False,
            "eligible_as_blind_sealed_audit": False,
        },
        "splits": split_summary,
    }


def load_train_json(path: Path) -> tuple[list[dict[str, Any]], str]:
    if path.name.casefold() != "train.json":
        raise ValueError("only the pinned publisher train.json filename is accepted")
    payload = path.read_bytes()
    sha256 = hashlib.sha256(payload).hexdigest()
    if sha256 != PINNED_TRAIN_SHA256:
        raise ValueError("publisher train.json SHA-256 does not match the pinned source")
    rows = json.loads(payload)
    if not isinstance(rows, list):
        raise ValueError("expected the publisher's train.json top-level list")
    return rows, sha256


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit VizWiz publisher train annotations only; never open val/test files."
    )
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, source_sha256 = load_train_json(args.train_json)
    receipt = audit_train_annotations(rows, source_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
