"""Score completed blinded BSD35k-CS label reviews against the restricted key."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

AMBIGUOUS = "AMBIGUOUS_OR_OTHER"
SAMPLE_COUNT = 457
SAMPLE_ID_ORDER_SHA256 = "068fff000e8495e41408baefe9fdb6a36d193b0a007204df15e355130c5c778e"
REQUIRED_RESPONSE_FIELDS = {
    "blind_id",
    "judgment",
    "confidence_1_to_5",
    "ambiguous_reason",
    "notes",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_key(
    path: Path,
) -> tuple[dict[str, dict[str, str]], str, list[dict[str, str]], set[str]]:
    key = json.loads(path.read_text(encoding="utf-8"))
    if key.get("status") != "RESTRICTED_KEY_KEEP_SEPARATE_FROM_REVIEWERS":
        raise ValueError("restricted review key has an unexpected status")
    rows = key.get("rows")
    if not isinstance(rows, list) or len(rows) != SAMPLE_COUNT:
        raise ValueError("restricted key must contain the frozen 457 review rows")
    ordered_ids = [str(row.get("sound_id", "")) for row in rows]
    if any(not sound_id for sound_id in ordered_ids) or len(set(ordered_ids)) != SAMPLE_COUNT:
        raise ValueError("restricted key contains missing or duplicate source IDs")
    id_hash = _sha256(("\n".join(ordered_ids) + "\n").encode("utf-8"))
    if id_hash != SAMPLE_ID_ORDER_SHA256:
        raise ValueError("restricted key does not match the frozen sample ID order")
    by_blind_id: dict[str, dict[str, str]] = {}
    excluded: list[dict[str, str]] = []
    classes: set[str] = set()
    for row in rows:
        class_name = str(row.get("source_class", ""))
        if not class_name:
            raise ValueError("restricted key contains a missing source class")
        classes.add(class_name)
        review_status = row.get("review_status", "reviewable")
        if review_status == "reviewable":
            blind_id = str(row.get("blind_id", ""))
            if not blind_id or blind_id in by_blind_id:
                raise ValueError("restricted key contains missing or duplicate blind IDs")
            by_blind_id[blind_id] = row
        elif review_status == "excluded_duration":
            if row.get("exclusion_reason") != "duration_exceeds_30_seconds":
                raise ValueError("restricted key has an unsupported exclusion reason")
            excluded.append(row)
        else:
            raise ValueError("restricted key has an unsupported review status")
    if not by_blind_id:
        raise ValueError("restricted key has no reviewable audio")
    return by_blind_id, id_hash, excluded, classes


def _load_responses(
    path: Path, expected_ids: set[str], valid_labels: set[str]
) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not REQUIRED_RESPONSE_FIELDS.issubset(reader.fieldnames):
            raise ValueError(f"{path.name} is missing required response columns")
        rows: dict[str, dict[str, str]] = {}
        for raw in reader:
            blind_id = str(raw.get("blind_id", "")).strip()
            judgment = str(raw.get("judgment", "")).strip().upper()
            if not blind_id or blind_id in rows:
                raise ValueError(f"{path.name} contains a missing or duplicate blind ID")
            if blind_id not in expected_ids:
                raise ValueError(f"{path.name} contains an unknown blind ID")
            if judgment != AMBIGUOUS:
                judgment = judgment.casefold()
                if judgment not in valid_labels:
                    raise ValueError(f"{path.name} contains an invalid taxonomy judgment")
            confidence_text = str(raw.get("confidence_1_to_5", "")).strip()
            try:
                confidence = int(confidence_text)
            except ValueError as exc:
                raise ValueError(f"{path.name} has a missing or invalid confidence") from exc
            if confidence < 1 or confidence > 5:
                raise ValueError(f"{path.name} confidence must be between 1 and 5")
            reason = str(raw.get("ambiguous_reason", "")).strip()
            if judgment == AMBIGUOUS and not reason:
                raise ValueError(f"{path.name} must explain an ambiguous-or-other judgment")
            rows[blind_id] = {
                "judgment": judgment,
                "confidence_1_to_5": str(confidence),
                "ambiguous_reason": reason,
                "notes": str(raw.get("notes", "")).strip(),
            }
    if set(rows) != expected_ids:
        missing = len(expected_ids - rows.keys())
        raise ValueError(f"{path.name} is incomplete: missing {missing} review rows")
    return rows


def _reviewer_summary(
    key_by_id: dict[str, dict[str, str]], responses: dict[str, dict[str, str]], classes: list[str]
) -> dict[str, Any]:
    exact = 0
    nonambiguous = 0
    nonambiguous_exact = 0
    ambiguous = 0
    by_class: dict[str, dict[str, Any]] = {}
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for blind_id, key_row in key_by_id.items():
        source_label = str(key_row["source_class"])
        judgment = responses[blind_id]["judgment"]
        confusion[source_label][judgment] += 1
        class_summary = by_class.setdefault(
            source_label,
            {"n": 0, "publisher_label_agreement_n": 0, "ambiguous_n": 0},
        )
        class_summary["n"] += 1
        if judgment == AMBIGUOUS:
            ambiguous += 1
            class_summary["ambiguous_n"] += 1
        else:
            nonambiguous += 1
            if judgment == source_label:
                exact += 1
                nonambiguous_exact += 1
                class_summary["publisher_label_agreement_n"] += 1
    for _label, row in by_class.items():
        row["publisher_label_agreement_rate_all"] = row["publisher_label_agreement_n"] / row["n"]
        nonambiguous_n = row["n"] - row["ambiguous_n"]
        row["publisher_label_agreement_rate_nonambiguous"] = (
            row["publisher_label_agreement_n"] / nonambiguous_n if nonambiguous_n else None
        )
        row["ambiguous_rate"] = row["ambiguous_n"] / row["n"]
    return {
        "n": len(responses),
        "publisher_label_agreement_rate_all": exact / len(responses),
        "publisher_label_agreement_rate_nonambiguous": (
            nonambiguous_exact / nonambiguous if nonambiguous else None
        ),
        "nonambiguous_n": nonambiguous,
        "ambiguous_n": ambiguous,
        "ambiguous_rate": ambiguous / len(responses),
        "macro_publisher_label_agreement_rate_all": sum(
            row["publisher_label_agreement_rate_all"] for row in by_class.values()
        )
        / len(by_class),
        "per_source_class": dict(sorted(by_class.items())),
        "confusion_counts_by_source_class": {
            label: dict(sorted(confusion[label].items())) for label in sorted(confusion)
        },
    }


def _interrater_summary(
    first: dict[str, dict[str, str]], second: dict[str, dict[str, str]]
) -> dict[str, Any]:
    labels = sorted(
        {row["judgment"] for row in first.values()}
        | {row["judgment"] for row in second.values()}
    )
    n = len(first)
    agreement_n = sum(first[item]["judgment"] == second[item]["judgment"] for item in first)
    first_counts = Counter(row["judgment"] for row in first.values())
    second_counts = Counter(row["judgment"] for row in second.values())
    expected = sum(first_counts[label] * second_counts[label] for label in labels) / (n * n)
    observed = agreement_n / n
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return {
        "n": n,
        "raw_agreement_n": agreement_n,
        "raw_agreement_rate": observed,
        "cohen_kappa_nominal": kappa,
        "disagreement_n": n - agreement_n,
    }


def score_reviews(
    *, key_path: Path, reviewer_one_path: Path, reviewer_two_path: Path
) -> dict[str, Any]:
    """Validate complete reviewer sheets and report source-label agreement and reliability."""
    key_by_id, id_hash, excluded, class_set = _load_key(key_path)
    classes = sorted(class_set)
    if len(classes) != 23 or "" in classes:
        raise ValueError("restricted key must represent all 23 frozen source classes")
    expected_ids = set(key_by_id)
    valid_labels = set(classes)
    reviewer_one = _load_responses(reviewer_one_path, expected_ids, valid_labels)
    reviewer_two = _load_responses(reviewer_two_path, expected_ids, valid_labels)
    disagreements = sorted(
        blind_id
        for blind_id in expected_ids
        if reviewer_one[blind_id]["judgment"] != reviewer_two[blind_id]["judgment"]
    )
    return {
        "schema_version": 1,
        "status": (
            "BLIND_REVIEW_SCORED_ADJUDICATION_REQUIRED"
            if disagreements
            else "BLIND_REVIEW_SCORED_NO_DISAGREEMENTS"
        ),
        "interpretation": (
            "Agreement with publisher labels is descriptive label-audit evidence, not "
            "model accuracy "
            "or proof that the publisher labels are ground truth."
        ),
        "sample_count": SAMPLE_COUNT,
        "reviewable_sample_count": len(expected_ids),
        "duration_excluded_count": len(excluded),
        "duration_exclusion_reason_counts": {
            reason: sum(row.get("exclusion_reason") == reason for row in excluded)
            for reason in sorted({row.get("exclusion_reason", "") for row in excluded})
        },
        "sample_id_order_sha256": id_hash,
        "reviewer_one": _reviewer_summary(key_by_id, reviewer_one, classes),
        "reviewer_two": _reviewer_summary(key_by_id, reviewer_two, classes),
        "interrater": _interrater_summary(reviewer_one, reviewer_two),
        "items_requiring_adjudication": disagreements,
        "corpus_fit_admission": False,
        "sealed_evaluation_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restricted_key", type=Path)
    parser.add_argument("reviewer_one_csv", type=Path)
    parser.add_argument("reviewer_two_csv", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("review scoring output must be new")
    report = score_reviews(
        key_path=args.restricted_key,
        reviewer_one_path=args.reviewer_one_csv,
        reviewer_two_path=args.reviewer_two_csv,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
