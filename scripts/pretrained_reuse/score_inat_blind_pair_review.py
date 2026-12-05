"""Score two completed blinded reviews as exploratory data-quality evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

if __package__:
    from .validate_inat_blind_pair_review_package import validate_package
else:
    from validate_inat_blind_pair_review_package import validate_package

GUESS_LABELS = {
    "bird",
    "mammal",
    "insect",
    "amphibian",
    "reptile",
    "snail or slug",
    "crustacean",
    "other / unclear",
}
PAIR_LABELS = {"yes", "no", "uncertain"}
CSV_FIELDS = {
    "blind_id",
    "image_guess",
    "audio_guess",
    "pair_plausible",
    "confidence_1_to_5",
    "notes",
}
CLASS_TO_GUESS = {
    "aves": "bird",
    "mammalia": "mammal",
    "insecta": "insect",
    "amphibia": "amphibian",
    "reptilia": "reptile",
    "gastropoda": "snail or slug",
    "malacostraca": "crustacean",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_completed_sheet(path: Path, expected_ids: list[str]) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or set(reader.fieldnames) != CSV_FIELDS:
            raise ValueError(f"unexpected reviewer CSV fields in {path.name}")
        rows = list(reader)
    row_ids = [row.get("blind_id", "") for row in rows]
    if row_ids != expected_ids:
        raise ValueError(f"reviewer IDs or order differ from the blind package in {path.name}")

    completed = {}
    for row in rows:
        blind_id = row["blind_id"]
        normalized = {
            key: (row.get(key) or "").strip().casefold()
            for key in CSV_FIELDS - {"blind_id", "notes"}
        }
        for key in ("image_guess", "audio_guess"):
            if normalized[key] not in GUESS_LABELS:
                raise ValueError(f"incomplete or unsupported {key} for {blind_id} in {path.name}")
        if normalized["pair_plausible"] not in PAIR_LABELS:
            raise ValueError(
                f"incomplete or unsupported pair_plausible for {blind_id} in {path.name}"
            )
        try:
            confidence = int(normalized["confidence_1_to_5"])
        except ValueError as exc:
            raise ValueError(f"confidence must be an integer from 1 to 5 for {blind_id}") from exc
        if confidence not in range(1, 6):
            raise ValueError(f"confidence must be an integer from 1 to 5 for {blind_id}")
        normalized["confidence_1_to_5"] = str(confidence)
        normalized["notes"] = row.get("notes", "").strip()
        completed[blind_id] = normalized
    return completed


def _agreement(left: list[str], right: list[str]) -> dict:
    if not left or len(left) != len(right):
        raise ValueError("agreement requires two equal, nonempty response lists")
    count = len(left)
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / count
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(
        left_counts[label] * right_counts[label] for label in set(left) | set(right)
    ) / (count * count)
    kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    return {"n": count, "raw_agreement": observed, "cohen_kappa": kappa}


def score_review(
    package_dir: Path,
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    restricted_key_path: Path,
) -> dict:
    if reviewer_a_path.resolve() == reviewer_b_path.resolve():
        raise ValueError("two distinct reviewer files are required")
    package = validate_package(package_dir, decode_media=False)
    expected_ids = [f"pair-{index:03d}" for index in range(1, package["blind_pairs"] + 1)]

    # Validate both blind sheets before opening the restricted label key.
    reviews_a = _read_completed_sheet(reviewer_a_path, expected_ids)
    reviews_b = _read_completed_sheet(reviewer_b_path, expected_ids)

    key = json.loads(restricted_key_path.read_text(encoding="utf-8"))
    if key.get("format") != "inat_paired_asset_blind_review_restricted_key_v1":
        raise ValueError("unexpected restricted key format")
    if key.get("sanitized_media_manifest_sha256") != package["media_manifest_sha256"]:
        raise ValueError("restricted key is not bound to this sanitized media manifest")
    records = key.get("records")
    if not isinstance(records, list):
        raise ValueError("restricted key is missing records")
    labels = {
        row.get("blind_id"): row.get("class_name", "").strip().casefold()
        for row in records
    }
    if set(labels) != set(expected_ids) or any(
        label not in CLASS_TO_GUESS for label in labels.values()
    ):
        raise ValueError("restricted key IDs or class labels differ from the blind packet")
    if len(records) != len(labels):
        raise ValueError("restricted key contains duplicate blind IDs")

    modality = {}
    for field in ("image_guess", "audio_guess"):
        per_reviewer = []
        for review in (reviews_a, reviews_b):
            per_reviewer.append(
                sum(
                    review[blind_id][field] == CLASS_TO_GUESS[labels[blind_id]]
                    for blind_id in expected_ids
                )
                / len(expected_ids)
            )
        modality[field] = {
            "n": len(expected_ids),
            "reviewer_a_label_match_rate": per_reviewer[0],
            "reviewer_b_label_match_rate": per_reviewer[1],
        }

    agreement = {
        field: _agreement(
            [reviews_a[blind_id][field] for blind_id in expected_ids],
            [reviews_b[blind_id][field] for blind_id in expected_ids],
        )
        for field in ("image_guess", "audio_guess", "pair_plausible")
    }
    pair_counts = {
        reviewer: dict(
            sorted(
                Counter(rows[blind_id]["pair_plausible"] for blind_id in expected_ids).items()
            )
        )
        for reviewer, rows in (("a", reviews_a), ("b", reviews_b))
    }
    return {
        "format": "inat_blind_pair_review_scored_summary_v1",
        "status": "EXPLORATORY_DATA_QUALITY_REVIEW_ONLY_NOT_MODEL_EVALUATION",
        "n_pairs": len(expected_ids),
        "package_media_manifest_sha256": package["media_manifest_sha256"],
        "reviewer_a_sha256": _sha256(reviewer_a_path),
        "reviewer_b_sha256": _sha256(reviewer_b_path),
        "restricted_key_sha256": _sha256(restricted_key_path),
        "sample_selection_validation_independent": True,
        "human_label_match_rates": modality,
        "inter_rater_agreement": agreement,
        "pair_plausibility_counts": pair_counts,
        "limitations": [
            "small purposive train-only sample; not a prevalence estimate or benchmark",
            "reviewer independence is a procedural attestation and cannot be proven from CSV files",
            "human label match does not establish modality necessity or model accuracy",
            "local identity and content screens do not prove global pretraining non-exposure",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("reviewer_a_csv", type=Path)
    parser.add_argument("reviewer_b_csv", type=Path)
    parser.add_argument("restricted_key_json", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = score_review(
            args.package_dir,
            args.reviewer_a_csv,
            args.reviewer_b_csv,
            args.restricted_key_json,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
