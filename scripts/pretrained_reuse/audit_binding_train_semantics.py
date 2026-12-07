"""Independently verify binding TRAIN targets from question, state, and options."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from tiny_omni_decision.dataset import CLEVR4_TAXONOMIES

EXPECTED_TRAIN_SHA256 = "89f1f2dff2a3ea1bdddc8a488fab454889a3a04cc803e34962937597db3b91e1"
EXPECTED_ROWS = 8192
QUESTION_FIELD = {
    question: field
    for field, questions in {
        "color": (
            "Which color appears on the objects?",
            "Describe the color shown in this observation.",
            "Choose the answer that names the objects' color.",
            "Set aside shape, surface category, and number. Report the color.",
            "What color should be recorded for these objects?",
            "I need the color, without their quantity, shape, or surface category.",
            "Tell me the color of the objects being observed.",
            "Choose their color rather than their shape, surface category, or count.",
            "What is their observed color?",
            "Provide the color; the other recorded properties do not answer this query.",
            "Which answer describes the coloration visible here?",
            "Disregard the object's form, surface category, and quantity; give the color.",
        ),
        "texture": (
            "Which surface category do the objects exhibit?",
            "Describe their surface appearance category.",
            "Choose the answer naming the objects' texture.",
            "Set aside color, shape, and number. Report the surface category.",
            "What texture should be recorded for these objects?",
            "I need the surface category, without their color, quantity, or shape.",
            "Tell me the surface category of the objects being observed.",
            "Choose their texture rather than their shape, color, or count.",
            "What is their observed surface category?",
            "Provide the texture; the other recorded properties do not answer this query.",
            "Which answer describes how the surfaces are categorized?",
            "Disregard the object's form, color, and quantity; give its surface category.",
        ),
        "count": (
            "How many objects are present?",
            "Give the number of objects in the observation.",
            "Choose the answer stating how many objects are visible.",
            "Set aside color, shape, and surface category. Report the number of objects.",
            "What total should be recorded when the objects are counted?",
            "I need the quantity of objects, without their color, shape, or surface category.",
            "Tell me the total number of objects being observed.",
            "Choose their count rather than their shape, color, or surface category.",
            "How many separate objects does this observation contain?",
            "Provide the object count; the other recorded properties do not answer this query.",
            "What is the cardinality of the observed collection of objects?",
            "Disregard color, form, and surface category; give the number of objects.",
        ),
        "shape": (
            "Which object shape do the objects have?",
            "Describe the object form shown in this observation.",
            "Choose the answer naming the objects' shape.",
            "Set aside color, surface category, and number. Report the object form.",
            "What shape should be recorded for these objects?",
            "I need the object form, without their color, quantity, or surface category.",
            "Tell me the object form of the objects being observed.",
            "Choose their shape rather than their surface category, color, or count.",
            "What is their observed object shape?",
            "Provide the shape; the other recorded properties do not answer this query.",
            "Which answer identifies the objects' form?",
            "Disregard color, surface category, and quantity; give the object's form.",
        ),
    }.items()
    for question in questions
}


def _candidate_id(text: str) -> tuple[str, str]:
    """Parse only visible candidate text; do not consult stored IDs or labels."""
    matches = []
    for field, values in CLEVR4_TAXONOMIES.items():
        for value in values:
            value = str(value)
            forms = (
                rf"{re.escape(field)}:\s*{re.escape(value)}",
                rf"The {re.escape(field)} is {re.escape(value)}\.",
                rf"Reported {re.escape(field)}:\s*{re.escape(value)}\.",
                rf"{re.escape(value)} is the observed {re.escape(field)}\.",
            )
            if any(re.fullmatch(form, text) for form in forms):
                matches.append((field, value))
    if len(matches) != 1:
        raise ValueError("option text does not identify exactly one known field/value")
    return matches[0]


def derive_public_answer(question: str, state_text: str, options: list[str]) -> tuple[str, str]:
    """Compute the correct candidate from question, state, and displayed options."""
    if question not in QUESTION_FIELD:
        raise ValueError("unsupported question wording")
    if not isinstance(state_text, str) or not isinstance(options, list) or not options:
        raise ValueError("state text and nonempty options required")
    state = json.loads(state_text)
    if not isinstance(state, dict) or set(state) != set(CLEVR4_TAXONOMIES):
        raise ValueError("state must contain exactly the four declared fields")
    state = {field: str(value) for field, value in state.items()}
    if any(state[field] not in CLEVR4_TAXONOMIES[field] for field in state):
        raise ValueError("state contains an unknown value")
    candidates = [_candidate_id(option) for option in options]
    if len(set(candidates)) != len(candidates):
        raise ValueError("duplicate semantic candidates")
    expected = (QUESTION_FIELD[question], state[QUESTION_FIELD[question]])
    if candidates.count(expected) != 1:
        raise ValueError("question-derived answer is missing or duplicated")
    return f"{expected[0]}:{expected[1]}", options[candidates.index(expected)]


def audit_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("TRAIN rows required")
    per_field: dict[str, Counter[str]] = {}
    questions: dict[str, set[str]] = {}
    states: dict[str, set[str]] = {}
    matches = 0
    for row in rows:
        if row.get("split") != "train":
            raise ValueError("binding TRAIN audit received a non-TRAIN row")
        # Derive answers before reading target, target_id, field, or supervision.
        question, state_text, options = row["question"], row["state"], row["options"]
        target_id, target = derive_public_answer(question, state_text, options)
        reversed_answer = derive_public_answer(
            question, state_text, list(reversed(options))
        )
        if reversed_answer != (target_id, target):
            raise ValueError("derived answer changed under option reversal")
        field = QUESTION_FIELD[question]
        per_field.setdefault(field, Counter())[target_id.split(":", 1)[1]] += 1
        questions.setdefault(field, set()).add(question)
        states.setdefault(field, set()).add(hashlib.sha256(state_text.encode()).hexdigest())
        if row.get("target") == target and row.get("target_id") == target_id:
            matches += 1
        else:
            raise ValueError("stored target does not match independently derived answer")
    return {
        "rows": len(rows),
        "distinct_states": len({value for group in states.values() for value in group}),
        "semantic_task_count": len(per_field),
        "option_order_invariance_rows_checked": len(rows),
        "target_matches": matches,
        "target_mismatch_rows": len(rows) - matches,
        "by_field": {
            field: {
                "rows": sum(counts.values()),
                "unique_states": len(states[field]),
                "distinct_questions": len(questions[field]),
                "target_value_counts": dict(sorted(counts.items())),
            }
            for field, counts in sorted(per_field.items())
        },
    }


def run(input_path: Path, output_path: Path) -> dict[str, Any]:
    payload = input_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != EXPECTED_TRAIN_SHA256:
        raise ValueError(f"pinned binding TRAIN SHA-256 mismatch: {digest}")
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} binding TRAIN rows, got {len(rows)}")
    audit = audit_rows(rows)
    result = {
        "schema_version": 1,
        "id": "binding-train-semantic-label-audit-20261208",
        "status": (
            "PASS_SEMANTIC_LABELS_MATCH"
            if audit["target_mismatch_rows"] == 0
            else "FAIL_SEMANTIC_LABEL_MISMATCH"
        ),
        "input_sha256": digest,
        "comparison_split": "train",
        "label_blind_derivation": True,
        "audit": audit,
        "optimizer_updates": 0,
        "gpu_used": False,
        "sealed_audit_loaded": False,
        "limits": [
            "Synthetic structured-state label consistency does not establish real-world or "
            "multimodal task quality.",
            "No model predictions or non-TRAIN split were read.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
