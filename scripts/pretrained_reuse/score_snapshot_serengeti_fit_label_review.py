"""Score completed blind reviews for the pinned Snapshot fit-label packet."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

PUBLIC_FIELDS = {"review_id", "task", "species", "answer", "confidence", "visibility", "notes"}
PRESENCE_ANSWERS = {"yes", "no", "uncertain"}
COUNT_ANSWERS = {*(str(value) for value in range(1, 11)), "11-50", "51+", "uncertain"}
VISIBILITY = {"clear", "partial", "obscured"}
EXPECTED_PACKET_MANIFEST_SHA256 = "eef59fad56fc3256df27951351b1d4017b3fd94c8ec8448b4104f1275e2b10ea"
EXPECTED_ANSWER_KEY_SHA256 = "4a844adde5ffe4e4ad8e8390a7f2d0f15cd02c78d7fb2ad77dc7c646829d1413"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_public_packet(packet_dir: Path) -> tuple[dict[str, Any], str]:
    manifest_path = packet_dir / "packet-manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    if _sha256_bytes(manifest_bytes) != EXPECTED_PACKET_MANIFEST_SHA256:
        raise ValueError("packet manifest differs from the pinned review sample")
    manifest = json.loads(manifest_bytes)
    if (
        manifest.get("source_labels_in_packet") is not False
        or manifest.get("event_and_site_ids_in_packet") is not False
        or manifest.get("validation_or_sealed_audit_used") is not False
        or manifest.get("status") != "BLINDED_FIT_ONLY_REVIEW_PACKET"
    ):
        raise ValueError("public packet manifest is not the expected blind fit-only packet")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or len(cases) != manifest.get("case_count") or not cases:
        raise ValueError("packet manifest case count is invalid")
    ids: set[str] = set()
    for item in cases:
        review_id = str(item.get("review_id", ""))
        task = item.get("task")
        species = item.get("species")
        if not review_id or review_id in ids or task not in {"presence", "count"} or not species:
            raise ValueError("packet manifest contains an invalid or duplicate case")
        ids.add(review_id)
        page = packet_dir / "images" / f"{review_id}.png"
        if not page.is_file():
            raise ValueError(f"packet image is missing: {review_id}")
        if _sha256_file(page) != item.get("page_sha256"):
            raise ValueError(f"packet image hash mismatch: {review_id}")
        if page.stat().st_size != item.get("page_bytes"):
            raise ValueError(f"packet image size mismatch: {review_id}")
    return manifest, _sha256_bytes(manifest_bytes)


def _read_completed_sheet(
    path: Path, public_cases: list[dict[str, Any]]
) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or set(reader.fieldnames) != PUBLIC_FIELDS:
            raise ValueError(f"unexpected reviewer CSV fields: {path.name}")
        rows = list(reader)
    expected_ids = [str(item["review_id"]) for item in public_cases]
    row_ids = [str(row.get("review_id", "")).strip() for row in rows]
    if row_ids != expected_ids:
        raise ValueError(
            f"reviewer IDs, order, or row count differ from the blind packet: {path.name}"
        )

    completed: dict[str, dict[str, str]] = {}
    for item, row in zip(public_cases, rows, strict=True):
        review_id = str(item["review_id"])
        task = str(row.get("task", "")).strip().casefold()
        species = str(row.get("species", "")).strip().casefold()
        if task != item["task"] or species != item["species"]:
            raise ValueError(f"task/species fields changed for {review_id} in {path.name}")
        answer = str(row.get("answer", "")).strip().casefold()
        valid_answers = PRESENCE_ANSWERS if task == "presence" else COUNT_ANSWERS
        if answer not in valid_answers:
            raise ValueError(f"missing or invalid answer for {review_id} in {path.name}")
        try:
            confidence = int(str(row.get("confidence", "")).strip())
        except ValueError as exc:
            raise ValueError(f"confidence must be an integer from 1 to 5 for {review_id}") from exc
        if confidence not in range(1, 6):
            raise ValueError(f"confidence must be an integer from 1 to 5 for {review_id}")
        visibility = str(row.get("visibility", "")).strip().casefold()
        if visibility not in VISIBILITY:
            raise ValueError(f"visibility must be clear, partial, or obscured for {review_id}")
        completed[review_id] = {
            "answer": answer,
            "confidence": str(confidence),
            "visibility": visibility,
            "notes": str(row.get("notes", "")).strip(),
        }
    return completed


def _agreement(left: list[str], right: list[str]) -> dict[str, Any]:
    if not left or len(left) != len(right):
        raise ValueError("inter-rater agreement requires two equal nonempty response lists")
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / n
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(left_counts[label] * right_counts[label] for label in set(left) | set(right)) / (
        n * n
    )
    kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    return {"n": n, "raw_agreement": observed, "cohen_kappa": kappa}


def score_review(
    packet_dir: Path,
    reviewer_one_path: Path,
    reviewer_two_path: Path,
    answer_key_path: Path,
) -> dict[str, Any]:
    if reviewer_one_path.resolve() == reviewer_two_path.resolve():
        raise ValueError("two separate reviewer sheets are required")
    if answer_key_path.resolve() in {reviewer_one_path.resolve(), reviewer_two_path.resolve()}:
        raise ValueError("the restricted answer key cannot be used as a reviewer sheet")

    manifest, manifest_sha256 = _read_public_packet(packet_dir)
    public_cases = manifest["cases"]
    # Fail closed on both review sheets before reading the restricted answer key.
    reviewer_one = _read_completed_sheet(reviewer_one_path, public_cases)
    reviewer_two = _read_completed_sheet(reviewer_two_path, public_cases)

    key_bytes = answer_key_path.read_bytes()
    if _sha256_bytes(key_bytes) != EXPECTED_ANSWER_KEY_SHA256:
        raise ValueError("restricted answer key differs from the pinned review sample")
    key = json.loads(key_bytes)
    if key.get("status") != "RESTRICTED_BLINDING_KEY_DO_NOT_SHOW_REVIEWERS":
        raise ValueError("unexpected restricted answer-key status")
    if key.get("inputs_sha256") != manifest.get("inputs_sha256"):
        raise ValueError("restricted answer key is not bound to this packet's pinned inputs")
    key_cases = key.get("cases")
    if not isinstance(key_cases, list) or len(key_cases) != len(public_cases):
        raise ValueError("restricted answer key has an invalid case count")
    key_by_id = {str(item.get("review_id", "")): item for item in key_cases}
    public_by_id = {str(item["review_id"]): item for item in public_cases}
    if len(key_by_id) != len(key_cases) or set(key_by_id) != set(public_by_id):
        raise ValueError("restricted answer-key IDs differ from the blind packet")

    results = []
    adjudication_ids = []
    for public in public_cases:
        review_id = str(public["review_id"])
        secret = key_by_id[review_id]
        if (secret.get("task"), secret.get("species")) != (public["task"], public["species"]):
            raise ValueError(f"restricted key task/species mismatch for {review_id}")
        if secret.get("case_type") not in {"targeted_review", "matched_control"}:
            raise ValueError(f"unsupported key case type for {review_id}")
        if secret.get("cohort_target") is None or secret.get("expert_target") is None:
            raise ValueError(f"restricted key is missing source targets for {review_id}")

        left = reviewer_one[review_id]
        right = reviewer_two[review_id]
        same_answer = left["answer"] == right["answer"]
        requires_adjudication = (
            not same_answer
            or left["answer"] == "uncertain"
            or right["answer"] == "uncertain"
            or left["visibility"] != "clear"
            or right["visibility"] != "clear"
        )
        if requires_adjudication:
            adjudication_ids.append(review_id)
        results.append(
            {
                "review_id": review_id,
                "task": public["task"],
                "species": public["species"],
                "case_type": secret["case_type"],
                "reviewer_one": left,
                "reviewer_two": right,
                "reviewers_agree": same_answer,
                "requires_adjudication": requires_adjudication,
                "cohort_target": secret["cohort_target"],
                "expert_target": secret["expert_target"],
                "reviewer_one_matches_cohort": left["answer"]
                == str(secret["cohort_target"]).casefold(),
                "reviewer_one_matches_expert": left["answer"]
                == str(secret["expert_target"]).casefold(),
                "reviewer_two_matches_cohort": right["answer"]
                == str(secret["cohort_target"]).casefold(),
                "reviewer_two_matches_expert": right["answer"]
                == str(secret["expert_target"]).casefold(),
                "training_label_changed": False,
            }
        )

    return {
        "format": "snapshot_serengeti_fit_blind_review_scored_v1",
        "status": "TARGETED_FIT_LABEL_REVIEW_ONLY_NOT_REPRESENTATIVE_OR_MODEL_EVALUATION",
        "packet_manifest_sha256": manifest_sha256,
        "reviewer_one_sha256": _sha256_file(reviewer_one_path),
        "reviewer_two_sha256": _sha256_file(reviewer_two_path),
        "restricted_answer_key_sha256": _sha256_bytes(key_bytes),
        "reviewed_cases": len(results),
        "inter_rater_agreement": {
            "answer": _agreement(
                [reviewer_one[item["review_id"]]["answer"] for item in results],
                [reviewer_two[item["review_id"]]["answer"] for item in results],
            ),
            "visibility": _agreement(
                [reviewer_one[item["review_id"]]["visibility"] for item in results],
                [reviewer_two[item["review_id"]]["visibility"] for item in results],
            ),
        },
        "requires_adjudication_review_ids": adjudication_ids,
        "cases": results,
        "limitations": [
            "purposive 5-disagreement/5-control fit-only sample is not representative",
            "reviewer independence cannot be proven from CSV files",
            "source-table comparisons do not establish ground truth",
            "training labels are never changed automatically",
            "this is not model validation, multimodal fusion evidence, or a sealed audit",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet_dir", type=Path)
    parser.add_argument("reviewer_one_csv", type=Path)
    parser.add_argument("reviewer_two_csv", type=Path)
    parser.add_argument("restricted_answer_key_json", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite output: {args.output}")
    try:
        result = score_review(
            args.packet_dir,
            args.reviewer_one_csv,
            args.reviewer_two_csv,
            args.restricted_answer_key_json,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
