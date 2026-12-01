"""Audit JCommonsenseMorality train/dev pair and template overlap.

This is a metadata/text-only audit. It deliberately does not accept or read the
official test file and does not claim that adjacent rows are authoritative pair
IDs. The source release does not publish pair IDs or its split-generation code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import TypedDict


class Example(TypedDict):
    text: str
    label: int


def load_split(path: Path) -> list[Example]:
    """Load one released split without opening any other split."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"sent", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must contain sent and label columns")
        examples: list[Example] = []
        for row in reader:
            text = unicodedata.normalize("NFKC", row["sent"] or "").strip()
            if not text:
                raise ValueError(f"{path} contains an empty sentence")
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"{path} contains unsupported label {label}")
            examples.append({"text": text, "label": label})
    return examples


def pair_skeleton(left: str, right: str) -> str:
    """Replace differing spans in two candidate pair texts with one marker."""
    pieces: list[str] = []
    for tag, i1, i2, _j1, _j2 in SequenceMatcher(
        None, left, right, autojunk=False
    ).get_opcodes():
        pieces.append(left[i1:i2] if tag == "equal" else "¤")
    return "".join(pieces)


def split_audit(examples: list[Example]) -> dict[str, object]:
    """Summarize adjacent-row pair candidates and their inferred templates."""
    pair_count = len(examples) // 2
    discordant = 0
    similar_055 = 0
    skeletons: Counter[str] = Counter()
    for index in range(0, pair_count * 2, 2):
        left, right = examples[index], examples[index + 1]
        similarity = SequenceMatcher(
            None, left["text"], right["text"], autojunk=False
        ).ratio()
        discordant += left["label"] != right["label"]
        similar_055 += similarity >= 0.55
        skeletons[pair_skeleton(left["text"], right["text"])] += 1

    # A long literal stem is a conservative text-template candidate, not a
    # verified source-scene identity. Keep that distinction in the output.
    strict_templates = {
        skeleton
        for skeleton in skeletons
        if len(skeleton.replace("¤", "")) >= 8 and skeleton.count("¤") <= 3
    }
    repeated_templates = {
        skeleton for skeleton in strict_templates if skeletons[skeleton] > 1
    }
    return {
        "rows": len(examples),
        "candidate_adjacent_pairs": pair_count,
        "unpaired_final_row": len(examples) % 2,
        "candidate_pairs_with_opposite_labels": discordant,
        "candidate_pairs_with_char_similarity_at_least_0_55": similar_055,
        "candidate_pair_template_count": len(skeletons),
        "strict_template_rule": {
            "minimum_literal_characters": 8,
            "maximum_replacement_spans": 3,
            "identity_status": "heuristic; source pair/template IDs unavailable",
        },
        "strict_template_count": len(strict_templates),
        "repeated_strict_template_count": len(repeated_templates),
        "rows_in_repeated_strict_templates": 2
        * sum(skeletons[s] for s in repeated_templates),
        "repeated_strict_templates": [
            {
                "skeleton": skeleton,
                "candidate_pairs": skeletons[skeleton],
            }
            for skeleton in sorted(repeated_templates)
        ],
    }


def audit(train: list[Example], validation: list[Example]) -> dict[str, object]:
    train_audit = split_audit(train)
    validation_audit = split_audit(validation)
    # Include single-use strict templates as possible cross-split matches too.
    train_all = {
        pair_skeleton(train[i]["text"], train[i + 1]["text"])
        for i in range(0, len(train) - 1, 2)
        if len(pair_skeleton(train[i]["text"], train[i + 1]["text"]).replace("¤", ""))
        >= 8
    }
    validation_all = {
        pair_skeleton(validation[i]["text"], validation[i + 1]["text"])
        for i in range(0, len(validation) - 1, 2)
        if len(
            pair_skeleton(validation[i]["text"], validation[i + 1]["text"]).replace(
                "¤", ""
            )
        )
        >= 8
    }
    shared_templates = sorted(train_all & validation_all)
    return {
        "train": train_audit,
        "validation": validation_audit,
        "exact_normalized_sentence_overlap": len(
            {row["text"] for row in train} & {row["text"] for row in validation}
        ),
        "shared_pair_template_skeleton_count_literal_chars_at_least_8": len(
            shared_templates
        ),
        "shared_pair_template_candidate_pairs": {
            "train": sum(
                1
                for i in range(0, len(train) - 1, 2)
                if pair_skeleton(train[i]["text"], train[i + 1]["text"])
                in shared_templates
            ),
            "validation": sum(
                1
                for i in range(0, len(validation) - 1, 2)
                if pair_skeleton(
                    validation[i]["text"], validation[i + 1]["text"]
                )
                in shared_templates
            ),
        },
        "split_provenance": "UNKNOWN; adjacency is not a published pair ID",
        "test_accessed": False,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train = load_split(args.train)
    validation = load_split(args.validation)
    result = {
        "train_sha256": sha256(args.train),
        "validation_sha256": sha256(args.validation),
        "audit": audit(train, validation),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
