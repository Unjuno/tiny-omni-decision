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


def _source_groups(
    rows: list[dict[str, Any]],
    image_identity_sha256: dict[str, str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Connect records sharing a normalized question or exact image bytes."""
    parents = list(range(len(rows)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[max(left_root, right_root)] = min(left_root, right_root)

    question_owner: dict[str, int] = {}
    media_owner: dict[str, int] = {}
    for index, row in enumerate(rows):
        question = normalize_text(row["question"])
        if question in question_owner:
            union(index, question_owner[question])
        else:
            question_owner[question] = index

        if image_identity_sha256 is not None:
            filename = row["image"]
            media_hash = image_identity_sha256.get(filename)
            if not isinstance(media_hash, str) or re.fullmatch(r"[0-9a-f]{64}", media_hash) is None:
                raise ValueError("every train image needs a lowercase SHA-256 identity")
            if media_hash in media_owner:
                union(index, media_owner[media_hash])
            else:
                media_owner[media_hash] = index

    grouped_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped_rows[find(index)].append(row)

    components: dict[str, list[dict[str, Any]]] = {}
    for component_rows in grouped_rows.values():
        tokens = {f"question:{normalize_text(row['question'])}" for row in component_rows}
        if image_identity_sha256 is not None:
            tokens.update(
                f"image:{image_identity_sha256[row['image']]}" for row in component_rows
            )
        component_id = hashlib.sha256("\n".join(sorted(tokens)).encode("utf-8")).hexdigest()
        components[component_id] = component_rows
    return components


def _assign_source_groups(
    rows: list[dict[str, Any]],
    seed: str = DEFAULT_SEED,
    image_identity_sha256: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, int], dict[str, str]]:
    """Keep source groups intact; holdout is label-blind, train/val stratified."""
    groups = _source_groups(rows, image_identity_sha256)
    if not groups:
        raise ValueError("training annotations contain no source groups")

    largest_group = min(
        groups,
        key=lambda group_id: (
            -len(groups[group_id]),
            _digest(f"{seed}\0largest\0{group_id}"),
        ),
    )
    total_rows = len(rows)
    audit_target = SPLIT_FRACTIONS["source_holdout"] * total_rows
    audit_questions: set[str] = set()
    audit_rows = 0
    audit_order = sorted(
        (group_id for group_id in groups if group_id != largest_group),
        key=lambda group_id: _digest(f"{seed}\0source_holdout\0{group_id}"),
    )
    for group_id in audit_order:
        group_size = len(groups[group_id])
        if abs(audit_rows + group_size - audit_target) < abs(audit_rows - audit_target):
            audit_questions.add(group_id)
            audit_rows += group_size

    if not audit_questions and audit_order:
        selected = min(
            audit_order,
            key=lambda group_id: (
                abs(len(groups[group_id]) - audit_target),
                _digest(f"{seed}\0source_holdout\0{group_id}"),
            ),
        )
        audit_questions.add(selected)
        audit_rows = len(groups[selected])

    train_validation = [
        group_id for group_id in groups if group_id not in audit_questions
    ]
    train_validation_rows = sum(len(groups[group_id]) for group_id in train_validation)
    train_fraction = SPLIT_FRACTIONS["train"] / (
        SPLIT_FRACTIONS["train"] + SPLIT_FRACTIONS["validation"]
    )
    validation_fraction = 1.0 - train_fraction
    target_rows = {
        "train": train_validation_rows * train_fraction,
        "validation": train_validation_rows * validation_fraction,
    }
    group_positive = {
        group_id: sum(row["answerable"] == 1 for row in groups[group_id])
        for group_id in train_validation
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
    group_assignments = {group_id: "source_holdout" for group_id in audit_questions}
    group_assignments[largest_group] = "train"
    row_counts["train"] = len(groups[largest_group])
    positive_counts["train"] = sum(
        row["answerable"] == 1 for row in groups[largest_group]
    )

    for question in sorted(
        (item for item in train_validation if item != largest_group),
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
        group_assignments[question] = selected
        row_counts[selected] += size
        positive_counts[selected] += positives

    counts = dict(row_counts)
    counts["source_holdout"] = audit_rows
    image_to_split = {
        row["image"]: group_assignments[group_id]
        for group_id, component_rows in groups.items()
        for row in component_rows
    }
    image_to_component = {
        row["image"]: group_id
        for group_id, component_rows in groups.items()
        for row in component_rows
    }
    return image_to_split, counts, image_to_component


def audit_train_annotations(
    rows: list[dict[str, Any]],
    source_sha256: str,
    image_identity_sha256: dict[str, str] | None = None,
    image_identity_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Summarize train/validation without accessing source-holdout labels."""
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
    if image_identity_sha256 is not None and set(image_identity_sha256) != set(image_ids):
        raise ValueError("image identity manifest must cover exactly the train image references")

    assignments, split_row_counts, image_to_component = _assign_source_groups(
        rows, image_identity_sha256=image_identity_sha256
    )
    split_ids: dict[str, list[str]] = {split: [] for split in SPLIT_FRACTIONS}
    split_questions: dict[str, set[str]] = {split: set() for split in SPLIT_FRACTIONS}
    split_components: dict[str, set[str]] = {split: set() for split in SPLIT_FRACTIONS}
    split_largest_question_group: Counter[str] = Counter()
    split_question_rows: dict[str, Counter[str]] = {
        split: Counter() for split in SPLIT_FRACTIONS
    }
    split_media_hashes: dict[str, set[str]] = {split: set() for split in SPLIT_FRACTIONS}

    for row in rows:
        image = row["image"]
        question = normalize_text(row["question"])
        split = assignments[image]
        split_ids[split].append(image)
        split_questions[split].add(question)
        split_components[split].add(image_to_component[image])
        split_question_rows[split][question] += 1
        if image_identity_sha256 is not None:
            split_media_hashes[split].add(image_identity_sha256[image])
        if split in answerable_counts:
            answerable = row.get("answerable")
            answer_type = row.get("answer_type")
            answers = row.get("answers")
            if type(answerable) is not int or answerable not in (0, 1):
                raise ValueError("non-holdout rows must have a binary answerability label")
            if answer_type not in ANSWER_TYPES:
                raise ValueError("non-holdout rows have an unknown answer type")
            if (answer_type == "unanswerable") != (answerable == 0):
                raise ValueError("non-holdout answerability fields are inconsistent")
            if not isinstance(answers, list) or len(answers) != 10:
                raise ValueError("non-holdout rows must contain exactly ten human answers")
            for answer in answers:
                if (
                    not isinstance(answer, dict)
                    or not isinstance(answer.get("answer"), str)
                    or answer.get("answer_confidence") not in ANSWER_CONFIDENCE
                ):
                    raise ValueError("non-holdout row contains a malformed human answer")
            answerable_counts[split][answerable] += 1
            answer_type_counts[split][answer_type] += 1
            unanswerable_votes, agreement = _answerability_vote_summary(answerable, answers)
            crowd_unanswerable_vote_counts[split][unanswerable_votes] += 1
            crowd_label_agreement[split][agreement] += 1
            vote_confidence_counts[split].update(
                answer["answer_confidence"] for answer in answers
            )
    for split in SPLIT_FRACTIONS:
        split_largest_question_group[split] = max(
            split_question_rows[split].values(), default=0
        )

    assigned = set(assignments.values())
    if assigned != set(SPLIT_FRACTIONS):
        raise ValueError("source-group assignment did not populate every split")
    if sum(split_row_counts.values()) != len(rows):
        raise ValueError("question-group assignment lost or duplicated rows")

    question_sets = {split: split_questions[split] for split in SPLIT_FRACTIONS}
    image_sets = {split: set(ids) for split, ids in split_ids.items()}
    split_pairs = (
        ("train", "validation"),
        ("train", "source_holdout"),
        ("validation", "source_holdout"),
    )
    image_reference_overlap = sum(
        len(image_sets[left] & image_sets[right]) for left, right in split_pairs
    )
    question_overlap = sum(
        len(question_sets[left] & question_sets[right]) for left, right in split_pairs
    )
    if image_reference_overlap:
        raise ValueError("image references overlap across splits")
    if question_overlap:
        raise ValueError("normalized question content overlaps across splits")
    media_identity_overlap: int | None = None
    if image_identity_sha256 is not None:
        media_identity_overlap = sum(
            len(split_media_hashes[left] & split_media_hashes[right])
            for left, right in split_pairs
        )
        if media_identity_overlap:
            raise ValueError("exact media identity overlaps across splits")

    split_summary: dict[str, Any] = {}
    for split in SPLIT_FRACTIONS:
        summary: dict[str, Any] = {
            "rows": split_row_counts[split],
            "unique_images": len(image_sets[split]),
            "question_groups": len(split_questions[split]),
            "source_group_components": len(split_components[split]),
            "unique_media_assets": (
                len(split_media_hashes[split]) if image_identity_sha256 is not None else None
            ),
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
    identity_manifest_sha256 = image_identity_manifest_sha256
    if image_identity_sha256 is not None and identity_manifest_sha256 is None:
        identity_manifest_sha256 = hashlib.sha256(
            json.dumps(image_identity_sha256, sort_keys=True).encode("utf-8")
        ).hexdigest()
    return {
        "schema_version": 1,
        "source": "VizWiz-VQA publisher train annotations only",
        "source_train_json_sha256": source_sha256,
        "image_identity_manifest_sha256": identity_manifest_sha256,
        "seed": DEFAULT_SEED,
        "split_policy": (
            "70/15/15 connected source groups; question strings and, when supplied, "
            "exact image SHA-256 identities are kept together; largest group fixed to "
            "train; seeded size-only source holdout; label-stratified train/validation"
        ),
        "record_count": len(rows),
        "unique_image_references": len(set(image_ids)),
        "unique_normalized_questions": len(question_groups),
        "repeated_question_group_count": repeated_question_groups,
        "largest_question_group_rows": max(map(len, question_groups.values())),
        "validation_or_test_annotations_loaded": False,
        "split_integrity": {
            "normalized_question_overlap": question_overlap,
            "image_reference_overlap": image_reference_overlap,
            "media_identity_checked": image_identity_sha256 is not None,
            "media_identity_overlap": media_identity_overlap,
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
    parser.add_argument("--image-identity-manifest", type=Path)
    args = parser.parse_args()
    rows, source_sha256 = load_train_json(args.train_json)
    identity_hashes = None
    identity_manifest_sha256 = None
    if args.image_identity_manifest:
        manifest_bytes = args.image_identity_manifest.read_bytes()
        identity_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        identity_manifest = json.loads(manifest_bytes)
        if (
            identity_manifest.get("schema_version") != 1
            or identity_manifest.get("annotation_train_json_sha256") != source_sha256
            or identity_manifest.get("identity_kind") != "exact JPEG file-byte SHA-256"
            or not isinstance(identity_manifest.get("image_id_to_sha256"), dict)
        ):
            parser.error("image identity manifest is invalid or belongs to another train source")
        identity_hashes = identity_manifest["image_id_to_sha256"]
    receipt = audit_train_annotations(
        rows,
        source_sha256,
        image_identity_sha256=identity_hashes,
        image_identity_manifest_sha256=identity_manifest_sha256,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
