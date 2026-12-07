"""Independently verify numeric TRAIN targets from public decision inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EXPECTED_TRAIN_SHA256 = "c34b0d5ff04707b5af059f0886117583efd59808f5ec217fd995333aab644f9d"
EXPECTED_ROWS = 8192
EXTREMUM = re.compile(
    r"Pick the item whose (cost|risk|time) is (smallest|largest)\.", re.IGNORECASE
)
COUNT = re.compile(
    r"Count the items whose risk does not exceed (\d+)\.", re.IGNORECASE
)
FILTER_MIN_COST = re.compile(
    r"Choose the cheapest item with risk no greater than (\d+); "
    r"choose none if there is no qualifying item\.",
    re.IGNORECASE,
)
ITEM_OPTION = re.compile(r"Item ([A-Za-z0-9_-]+)\.", re.IGNORECASE)
NONE_OPTIONS = {"no item qualifies.", "none"}


def derive_public_answers(
    question: str, state_text: str, options: list[str]
) -> tuple[str, frozenset[str]]:
    """Derive valid answer option text using only question, state, and options.

    The function deliberately has no row/target/ID/task-metadata argument.
    Ties are returned as multiple semantically valid answers.
    """
    if not isinstance(question, str) or not isinstance(state_text, str):
        raise ValueError("question and state must be strings")
    if not isinstance(options, list) or not options or any(not isinstance(v, str) for v in options):
        raise ValueError("nonempty string options required")
    if len(set(_normalize(v) for v in options)) != len(options):
        raise ValueError("duplicate normalized options")
    try:
        state = json.loads(state_text)
    except json.JSONDecodeError as exc:
        raise ValueError("state is not valid JSON") from exc
    if (
        not isinstance(state, list)
        or not state
        or any(not isinstance(item, dict) for item in state)
        or any(not isinstance(item.get("id"), str) for item in state)
        or len({item["id"] for item in state}) != len(state)
    ):
        raise ValueError("state must contain uniquely identified items")

    match = EXTREMUM.fullmatch(question)
    if match:
        field, direction = match.groups()
        field = field.casefold()
        values = [_numeric(item, field) for item in state]
        extreme = min(values) if direction.casefold() == "smallest" else max(values)
        valid_ids = {item["id"] for item in state if _numeric(item, field) == extreme}
        answers = {_item_option(item_id) for item_id in valid_ids}
        task = f"extremum:{field}:{direction.casefold()}"
    else:
        match = COUNT.fullmatch(question)
        if match:
            threshold = int(match.group(1))
            expected = str(sum(_numeric(item, "risk") <= threshold for item in state))
            answers = {expected}
            task = "count:risk_not_exceed"
        else:
            match = FILTER_MIN_COST.fullmatch(question)
            if not match:
                raise ValueError("unsupported question wording")
            threshold = int(match.group(1))
            qualifying = [item for item in state if _numeric(item, "risk") <= threshold]
            if not qualifying:
                answers = {option for option in options if _normalize(option) in NONE_OPTIONS}
                if not answers:
                    raise ValueError("no-qualifier case lacks an explicit none option")
            else:
                cheapest = min(_numeric(item, "cost") for item in qualifying)
                answers = {
                    _item_option(item["id"])
                    for item in qualifying
                    if _numeric(item, "cost") == cheapest
                }
            task = "filter_min_cost:risk_not_exceed"

    option_norms = {_normalize(option): option for option in options}
    answer_norms = {_normalize(answer) for answer in answers}
    if not answer_norms.issubset(option_norms):
        raise ValueError("derived answer is absent from supplied options")
    return task, frozenset(option_norms[value] for value in answer_norms)


def audit_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive every answer before consulting stored target labels."""
    if not rows:
        raise ValueError("TRAIN rows are required")

    # This projection is the entire input to the independent semantic oracle.
    public_inputs = [(row["question"], row["state"], row["options"]) for row in rows]
    derived = [derive_public_answers(*public) for public in public_inputs]

    per_task: dict[str, dict[str, Any]] = {}
    state_sets: dict[str, set[str]] = defaultdict(set)
    target_matches: Counter[str] = Counter()
    target_valid: Counter[str] = Counter()
    ambiguous_rows: Counter[str] = Counter()
    unique_rows: Counter[str] = Counter()
    unresolved_target: Counter[str] = Counter()
    question_sets: dict[str, set[str]] = defaultdict(set)
    threshold_sets: dict[str, set[int]] = defaultdict(set)
    answer_counts: dict[str, Counter[str]] = defaultdict(Counter)
    none_answer_rows: Counter[str] = Counter()
    none_target_matches: Counter[str] = Counter()
    position_checks = 0

    for row, public, result in zip(rows, public_inputs, derived, strict=True):
        task, valid_answers = result
        question, state_text, options = public
        reversed_task, reversed_answers = derive_public_answers(
            question, state_text, list(reversed(options))
        )
        if task != reversed_task or valid_answers != reversed_answers:
            raise ValueError("derived semantic answer changed under option reversal")
        position_checks += 1

        if row.get("split") != "train":
            raise ValueError("numeric TRAIN audit received a non-TRAIN row")
        if row.get("target") not in options:
            raise ValueError("stored target is not a supplied option")

        task_result = per_task.setdefault(
            task,
            {
                "rows": 0,
                "unique_states": 0,
                "unique_semantic_answer_rows": 0,
                "ambiguous_tie_rows": 0,
                "unsupported_rows": 0,
                "unique_target_matches": 0,
                "unique_target_mismatches": 0,
                "ambiguous_target_in_valid_set": 0,
                "ambiguous_target_outside_valid_set": 0,
            },
        )
        task_result["rows"] += 1
        question_sets[task].add(question)
        threshold_match = COUNT.fullmatch(question) or FILTER_MIN_COST.fullmatch(question)
        if threshold_match:
            threshold_sets[task].add(int(threshold_match.group(1)))
        answer_key = " | ".join(sorted(_normalize(answer) for answer in valid_answers))
        answer_counts[task][answer_key] += 1
        if any(_normalize(answer) in NONE_OPTIONS for answer in valid_answers):
            none_answer_rows[task] += 1
            if _normalize(row["target"]) in NONE_OPTIONS:
                none_target_matches[task] += 1
        state = json.loads(state_text)
        state_hash = hashlib.sha256(
            json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        state_sets[task].add(state_hash)

        if len(valid_answers) == 1:
            unique_rows[task] += 1
            task_result["unique_semantic_answer_rows"] += 1
            if row["target"] in valid_answers:
                target_matches[task] += 1
                task_result["unique_target_matches"] += 1
            else:
                unresolved_target[task] += 1
                task_result["unique_target_mismatches"] += 1
        else:
            ambiguous_rows[task] += 1
            task_result["ambiguous_tie_rows"] += 1
            if row["target"] in valid_answers:
                target_valid[task] += 1
                task_result["ambiguous_target_in_valid_set"] += 1
            else:
                unresolved_target[task] += 1
                task_result["ambiguous_target_outside_valid_set"] += 1

    for task, task_result in per_task.items():
        task_result["unique_states"] = len(state_sets[task])
        task_result["distinct_questions"] = len(question_sets[task])
        task_result["distinct_thresholds"] = sorted(threshold_sets[task])
        task_result["semantic_answer_counts"] = dict(sorted(answer_counts[task].items()))
        task_result["none_answer_rows"] = none_answer_rows[task]
        task_result["none_target_matches"] = none_target_matches[task]
        task_result["unique_target_match_rate"] = (
            task_result["unique_target_matches"] / task_result["unique_semantic_answer_rows"]
            if task_result["unique_semantic_answer_rows"]
            else None
        )

    return {
        "rows": len(rows),
        "distinct_states": len({state for states in state_sets.values() for state in states}),
        "semantic_task_count": len(per_task),
        "option_order_invariance_rows_checked": position_checks,
        "unique_semantic_answer_rows": sum(unique_rows.values()),
        "ambiguous_tie_rows": sum(ambiguous_rows.values()),
        "unique_target_matches": sum(target_matches.values()),
        "ambiguous_target_in_valid_set": sum(target_valid.values()),
        "target_mismatch_rows": sum(unresolved_target.values()),
        "unsupported_or_unparseable_rows": 0,
        "by_task": dict(sorted(per_task.items())),
    }


def _numeric(item: dict[str, Any], field: str) -> int | float:
    value = item.get(field)
    if type(value) not in (int, float):
        raise ValueError(f"state field {field!r} must be numeric")
    return value


def _item_option(item_id: str) -> str:
    return f"Item {item_id}."


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def run(input_path: Path, output_path: Path) -> dict[str, Any]:
    data = input_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_TRAIN_SHA256:
        raise ValueError(f"pinned numeric TRAIN SHA-256 mismatch: {digest}")
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} numeric TRAIN rows, got {len(rows)}")
    result = {
        "schema_version": 1,
        "id": "numeric-train-semantic-label-audit-20261208",
        "status": "PENDING",
        "input_sha256": digest,
        "label_blind_derivation": True,
        "comparison_split": "train",
        "optimizer_updates": 0,
        "gpu_used": False,
        "sealed_audit_loaded": False,
        "audit": audit_rows(rows),
        "limits": [
            (
                "Public questions and states are synthetic; semantic consistency does not "
                "establish real-world task quality."
            ),
            (
                "Ambiguous ties are reported separately and are not treated as unique-label "
                "failures when the saved target is in the valid tie set."
            ),
            "No model predictions or evaluation split were read.",
        ],
    }
    result["status"] = (
        "PASS_SEMANTIC_LABELS_MATCH"
        if result["audit"]["target_mismatch_rows"] == 0
        and result["audit"]["unsupported_or_unparseable_rows"] == 0
        else "FAIL_SEMANTIC_LABEL_MISMATCH"
    )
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
    result = run(args.input, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
