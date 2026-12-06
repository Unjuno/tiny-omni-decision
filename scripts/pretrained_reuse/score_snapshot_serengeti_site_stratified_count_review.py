"""Score two completed, blinded Snapshot Serengeti count-review forms."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PUBLIC_FIELDS = {"review_id", "task", "species", "answer", "confidence", "visibility", "notes"}
COUNT_ANSWERS = {*map(str, range(1, 11)), "11-50", "51+", "uncertain"}
VISIBILITY = {"clear", "partial", "obscured"}
EXPECTED_PACKET_SHA256 = "45acc46593d3cd9adf137764d070343ab1b95d0bae7284c83b1996eb7374aa9c"
EXPECTED_KEY_SHA256 = "7e369657b0f1114ec644b802b9b4e15b50d9fb767a77883c3aa4babc9c374827"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_packet(packet_dir: Path) -> tuple[dict[str, Any], str]:
    manifest_bytes = (packet_dir / "packet-manifest.json").read_bytes()
    manifest_sha = _sha256(manifest_bytes)
    if manifest_sha != EXPECTED_PACKET_SHA256:
        raise ValueError("packet manifest differs from the pinned attempt-02 review sample")
    manifest = json.loads(manifest_bytes)
    if (
        manifest.get("status") != "BLINDED_FIT_ONLY_SITE_STRATIFIED_COUNT_REVIEW"
        or manifest.get("source_labels_in_packet") is not False
        or manifest.get("event_and_site_ids_in_packet") is not False
        or manifest.get("validation_or_sealed_audit_used") is not False
        or manifest.get("case_count") != 223
    ):
        raise ValueError("packet manifest is not the expected blind fit-only sample")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or len(cases) != 223:
        raise ValueError("packet must contain exactly 223 cases")
    ids: set[str] = set()
    for item in cases:
        review_id = str(item.get("review_id", ""))
        if not review_id or review_id in ids or item.get("task") != "count":
            raise ValueError("packet contains an invalid or duplicate count case")
        ids.add(review_id)
        page = packet_dir / "images" / f"{review_id}.png"
        if not page.is_file() or page.stat().st_size != item.get("page_bytes"):
            raise ValueError(f"review page is missing or has wrong size: {review_id}")
        if _sha256_file(page) != item.get("page_sha256"):
            raise ValueError(f"review page hash mismatch: {review_id}")
    return manifest, manifest_sha


def _read_sheet(path: Path, public_cases: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or set(reader.fieldnames) != PUBLIC_FIELDS:
            raise ValueError(f"unexpected response fields in {path.name}")
        rows = list(reader)
    expected_ids = [str(item["review_id"]) for item in public_cases]
    if [str(row.get("review_id", "")).strip() for row in rows] != expected_ids:
        raise ValueError(f"response IDs, order, or row count differ from packet: {path.name}")

    result: dict[str, dict[str, str]] = {}
    for public, row in zip(public_cases, rows, strict=True):
        review_id = str(public["review_id"])
        if (
            str(row.get("task", "")).strip().casefold() != "count"
            or str(row.get("species", "")).strip().casefold() != public["species"]
        ):
            raise ValueError(f"task/species changed for {review_id} in {path.name}")
        answer = str(row.get("answer", "")).strip().casefold()
        if answer not in COUNT_ANSWERS:
            raise ValueError(f"missing or invalid count answer for {review_id} in {path.name}")
        try:
            confidence = int(str(row.get("confidence", "")).strip())
        except ValueError as exc:
            raise ValueError(f"confidence must be 1–5 for {review_id} in {path.name}") from exc
        if confidence not in range(1, 6):
            raise ValueError(f"confidence must be 1–5 for {review_id} in {path.name}")
        visibility = str(row.get("visibility", "")).strip().casefold()
        if visibility not in VISIBILITY:
            raise ValueError(f"visibility must be clear/partial/obscured for {review_id}")
        result[review_id] = {
            "answer": answer,
            "confidence": str(confidence),
            "visibility": visibility,
            "notes": str(row.get("notes", "")).strip(),
        }
    return result


def _agreement(left: list[str], right: list[str]) -> dict[str, Any]:
    if not left or len(left) != len(right):
        raise ValueError("agreement requires two equal nonempty response lists")
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / n
    left_counts, right_counts = Counter(left), Counter(right)
    expected = sum(
        left_counts[label] * right_counts[label] for label in set(left) | set(right)
    ) / (n * n)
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
        raise ValueError("restricted answer key cannot be used as a reviewer sheet")

    manifest, manifest_sha = _read_packet(packet_dir)
    public_cases = manifest["cases"]
    # Validate both forms completely before touching the key bytes.
    reviewer_one = _read_sheet(reviewer_one_path, public_cases)
    reviewer_two = _read_sheet(reviewer_two_path, public_cases)

    key_bytes = answer_key_path.read_bytes()
    key_sha = _sha256(key_bytes)
    if key_sha != EXPECTED_KEY_SHA256:
        raise ValueError("restricted answer key differs from pinned attempt-02 key")
    key = json.loads(key_bytes)
    if (
        key.get("status") != "RESTRICTED_BLINDING_KEY_DO_NOT_SHOW_REVIEWERS"
        or key.get("inputs_sha256") != manifest.get("inputs_sha256")
    ):
        raise ValueError("restricted key is not bound to the pinned review packet")
    key_cases = key.get("cases")
    public_ids = [str(item["review_id"]) for item in public_cases]
    key_ids = (
        [str(item.get("review_id", "")) for item in key_cases]
        if isinstance(key_cases, list)
        else []
    )
    if not isinstance(key_cases, list) or key_ids != public_ids:
        raise ValueError("restricted-key IDs or order differ from the blind packet")

    results = []
    adjudication_ids = []
    per_bin: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "reviewer_one_exact": 0, "reviewer_two_exact": 0, "both_exact": 0}
    )
    for public, secret in zip(public_cases, key_cases, strict=True):
        review_id = str(public["review_id"])
        if (secret.get("task"), secret.get("species")) != ("count", public["species"]):
            raise ValueError(f"restricted key task/species mismatch for {review_id}")
        target = str(secret.get("consensus_count_bin", ""))
        if target not in COUNT_ANSWERS - {"uncertain"}:
            raise ValueError(f"restricted key has an invalid consensus target for {review_id}")
        left, right = reviewer_one[review_id], reviewer_two[review_id]
        left_exact = left["answer"] == target
        right_exact = right["answer"] == target
        same = left["answer"] == right["answer"]
        adjudicate = (
            not same
            or left["answer"] == "uncertain"
            or right["answer"] == "uncertain"
            or left["visibility"] != "clear"
            or right["visibility"] != "clear"
        )
        if adjudicate:
            adjudication_ids.append(review_id)
        cell = per_bin[target]
        cell["n"] += 1
        cell["reviewer_one_exact"] += int(left_exact)
        cell["reviewer_two_exact"] += int(right_exact)
        cell["both_exact"] += int(left_exact and right_exact)
        results.append(
            {
                "review_id": review_id,
                "species": public["species"],
                "reviewer_one": left,
                "reviewer_two": right,
                "reviewers_agree": same,
                "consensus_count_bin": target,
                "reviewer_one_matches_consensus": left_exact,
                "reviewer_two_matches_consensus": right_exact,
                "requires_adjudication": adjudicate,
                "training_label_changed": False,
            }
        )

    aggregate = {}
    for count_bin, values in sorted(per_bin.items()):
        n = values["n"]
        aggregate[count_bin] = {
            **values,
            "reviewer_one_exact_rate": values["reviewer_one_exact"] / n,
            "reviewer_two_exact_rate": values["reviewer_two_exact"] / n,
            "both_exact_rate": values["both_exact"] / n,
        }
    return {
        "format": "snapshot_serengeti_site_stratified_count_review_scored_v1",
        "status": "PURPOSIVE_FIT_LABEL_REVIEW_NOT_POPULATION_ACCURACY_OR_MODEL_EVALUATION",
        "packet_manifest_sha256": manifest_sha,
        "reviewer_one_sha256": _sha256_file(reviewer_one_path),
        "reviewer_two_sha256": _sha256_file(reviewer_two_path),
        "restricted_answer_key_sha256": key_sha,
        "reviewed_cases": len(results),
        "inter_rater_answer_agreement": _agreement(
            [reviewer_one[item["review_id"]]["answer"] for item in results],
            [reviewer_two[item["review_id"]]["answer"] for item in results],
        ),
        "consensus_exact_match_by_source_count_bin": aggregate,
        "requires_adjudication_review_ids": adjudication_ids,
        "cases": results,
        "limitations": [
            "purposive source-count-bin-stratified fit-only sample is not representative",
            "reviewer independence cannot be proven from CSV files",
            "visual judgments do not automatically replace consensus targets",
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
