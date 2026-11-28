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
SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.15, "sealed_audit": 0.15}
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


def _assign_question_groups(
    rows: list[dict[str, Any]], seed: str = DEFAULT_SEED
) -> tuple[dict[str, str], dict[str, int]]:
    """Assign whole normalized-question groups to 70/15/15 splits.

    The largest repeated question group is fixed to train first so it cannot
    dominate validation or sealed audit. Remaining groups are placed by a
    deterministic size-balancing rule. Labels are never consulted.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        question = normalize_text(row["question"])
        groups[question].append(row["image"])

    if not groups:
        raise ValueError("training annotations contain no question groups")

    ordered = sorted(
        groups.items(),
        key=lambda item: (-len(item[1]), _digest(f"{seed}\0{item[0]}")),
    )
    total_rows = len(rows)
    target_rows = {
        split: fraction * total_rows
        for split, fraction in SPLIT_FRACTIONS.items()
    }
    counts = Counter({"train": len(ordered[0][1])})
    assignments = {ordered[0][0]: "train"}

    for question, image_ids in ordered[1:]:
        group_size = len(image_ids)

        def cost(candidate: str, size: int = group_size) -> float:
            return sum(
                (
                    (
                        counts[split]
                        + (size if split == candidate else 0)
                        - target_rows[split]
                    )
                    / target_rows[split]
                )
                ** 2
                for split in SPLIT_FRACTIONS
            )

        selected = min(
            SPLIT_FRACTIONS,
            key=lambda split: (cost(split), _digest(f"{seed}\0{split}\0{question}")),
        )
        assignments[question] = selected
        counts[selected] += group_size

    return assignments, dict(counts)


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

    for index, row in enumerate(rows):
        required = {"image", "question", "answers", "answer_type", "answerable"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"row {index} is missing required fields")

        image = row["image"]
        question = row["question"]
        answerable = row["answerable"]
        answer_type = row["answer_type"]
        answers = row["answers"]
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"row {index} has an empty image reference")
        if not isinstance(question, str) or not normalize_text(question):
            raise ValueError(f"row {index} has an empty question")
        if answerable not in (0, 1):
            raise ValueError(f"row {index} has a non-binary answerability label")
        if answer_type not in ANSWER_TYPES:
            raise ValueError(f"row {index} has an unknown answer type")
        if (answer_type == "unanswerable") != (answerable == 0):
            raise ValueError(f"row {index} has inconsistent answerability fields")
        if not isinstance(answers, list) or len(answers) != 10:
            raise ValueError(f"row {index} must contain exactly ten human answers")
        for answer in answers:
            if (
                not isinstance(answer, dict)
                or not isinstance(answer.get("answer"), str)
                or answer.get("answer_confidence") not in ANSWER_CONFIDENCE
            ):
                raise ValueError(f"row {index} contains a malformed human answer")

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
                answerable_counts[split][row["answerable"]] += 1
                answer_type_counts[split][row["answer_type"]] += 1
                vote_confidence_counts[split].update(
                    answer["answer_confidence"] for answer in row["answers"]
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
        ("train", "sealed_audit"),
        ("validation", "sealed_audit"),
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
            "deterministic row-count balancing; no labels used for assignment"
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
            "sealed_audit_labels_summarized": False,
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
