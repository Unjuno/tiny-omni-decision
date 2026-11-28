"""Summarize image-dependent answer contrasts using only a TallyQA train array."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import TextIO


def iter_array_items(stream: TextIO, key: str = "train"):
    """Stream one top-level JSON array and stop before parsing subsequent keys."""
    marker = f'"{key}"'
    prefix = ""
    depth = 0
    in_string = False
    escaped = False
    found = False
    while char := stream.read(1):
        if in_string:
            prefix += char
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
                if depth == 1 and prefix.endswith(marker):
                    found = True
                    break
            continue
        if char == '"':
            in_string = True
            prefix += char
        else:
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            prefix = (prefix + char)[-len(marker):]
    if not found:
        raise ValueError(f"top-level {key!r} key not found")

    # Consume whitespace, colon, whitespace, then the array opener.
    while (char := stream.read(1)) and char.isspace():
        pass
    if char != ":":
        raise ValueError(f"top-level {key!r} key has no colon")
    while (char := stream.read(1)) and char.isspace():
        pass
    if char != "[":
        raise ValueError(f"top-level {key!r} value is not an array")

    decoder = json.JSONDecoder()
    buffer = ""
    need_separator = False
    while True:
        if not buffer:
            buffer = stream.read(65536)
            if not buffer:
                raise ValueError("unexpected EOF inside train array")
        buffer = buffer.lstrip()
        if not buffer:
            continue
        if buffer[0] == "]":
            return
        if need_separator:
            if buffer[0] != ",":
                raise ValueError("expected comma between train items")
            buffer = buffer[1:].lstrip()
            need_separator = False
            if not buffer:
                continue
        try:
            item, end = decoder.raw_decode(buffer)
        except json.JSONDecodeError:
            more = stream.read(65536)
            if not more:
                raise
            buffer += more
            continue
        yield item
        buffer = buffer[end:]
        need_separator = True


def audit_rows(rows: list[dict]) -> dict:
    by_question_image: dict[tuple[str, str], set[int]] = defaultdict(set)
    question_image_rows: dict[str, set[str]] = defaultdict(set)
    question_answers: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    malformed_options = 0
    for row in rows:
        question = row["normalized_question"]
        image_hash = row["media_sha256"]
        answer = int(row["answer"])
        option_values = {int(option["value"]) for option in row["options"]}
        malformed_options += option_values != set(range(16))
        by_question_image[(question, image_hash)].add(answer)
        question_image_rows[question].add(image_hash)
        question_answers[question][answer].add(image_hash)

    contradictions = [key for key, answers in by_question_image.items() if len(answers) > 1]
    eligible = {
        question: labels
        for question, labels in question_answers.items()
        if len(labels) > 1 and not any(q == question for q, _ in contradictions)
    }
    pair_upper_bound = sum(
        min(sum(map(len, labels.values())) // 2,
            sum(map(len, labels.values())) - max(map(len, labels.values())))
        for labels in eligible.values()
    )
    # A deterministic greedy packing prevents any image being reused across pairs.
    candidate_pairs = []
    for question, label_images in eligible.items():
        buckets = {label: sorted(images) for label, images in label_images.items()}
        while sum(map(len, buckets.values())) >= 2:
            nonempty = sorted(
                (label for label, images in buckets.items() if images),
                key=lambda label: (-len(buckets[label]), label),
            )
            if len(nonempty) < 2:
                break
            left_label, right_label = nonempty[:2]
            left = buckets[left_label].pop(0)
            right = buckets[right_label].pop(0)
            candidate_pairs.append((question, left, right))
    used_images: set[str] = set()
    disjoint_pairs = 0
    for _question, left, right in sorted(candidate_pairs):
        if left not in used_images and right not in used_images:
            used_images.update((left, right))
            disjoint_pairs += 1

    return {
        "train_rows": len(rows),
        "unique_normalized_questions": len(question_image_rows),
        "unique_image_hashes": len({row["media_sha256"] for row in rows}),
        "question_image_groups": len(by_question_image),
        "contradictory_question_image_groups": len(contradictions),
        "questions_with_multiple_answers_across_images": len(eligible),
        "images_in_cross_answer_question_groups": sum(
            len(question_image_rows[q]) for q in eligible
        ),
        "within_question_maximum_disjoint_pair_count": pair_upper_bound,
        "greedy_globally_image_disjoint_pairs": disjoint_pairs,
        "malformed_16_choice_rows": malformed_options,
        "pair_policy": (
            "largest answer buckets first; hash-sorted images; "
            "greedy global no-image-reuse"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    with args.manifest.open(encoding="utf-8") as stream:
        rows = list(iter_array_items(stream))
    result = {
        "source": str(args.manifest),
        "audit_scope": "top-level train array only",
        **audit_rows(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
