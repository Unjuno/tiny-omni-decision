"""Score counterbalanced Greatest Hits reviews against a pinned restricted key."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

FIELDS = ("material", "action", "reaction")
MODALITIES = ("audio", "video", "audio_video")
REVIEWERS = tuple(f"reviewer-{letter}" for letter in "abcdef")
OBSERVABILITY = {"clear", "ambiguous", "not_observable", "out_of_scope", "uncertain"}
LABELS = {
    "material": {
        "carpet",
        "ceramic",
        "cloth",
        "dirt",
        "drywall",
        "glass",
        "grass",
        "gravel",
        "leaf",
        "metal",
        "paper",
        "plastic",
        "plastic-bag",
        "rock",
        "tile",
        "water",
        "wood",
        "cannot_assign",
    },
    "action": {"hit", "scratch", "cannot_assign"},
    "reaction": {"deform", "rigid-motion", "scatter", "splash", "static", "cannot_assign"},
}
EXPERIMENT = "greatest-hits-label-observability-counterbalanced-20261203"
EXPECTED_KEY_SHA256 = "95ed09be3183b23b81f75cf9e3ba03d82ce219dc4d61d4e962fc27161d0c6b90"
EXPECTED_PACKAGE_SHA256 = "8acfd4527c2589412187133c73d6138717dae3eca9b53b1ce61a526140cc8f08"
EXPECTED_FORM_SHA256 = {
    "reviewer-a": "409dec63e53114548ab3b38970f1465b1c94bca314fa58d90daf9bcc2ae3e4fa",
    "reviewer-b": "050aae7a2937b8768c6a64c0632ad35524182d2a7c0b1e9e5c766df0663dfce2",
    "reviewer-c": "5fe222514d0b03016f3b3d0cc bfe36faf2c1c74e782b1436f78fa2cd7abcc8ad".replace(
        " ", ""
    ),
    "reviewer-d": "576df5f74a4547d5cca04c3c0977ed47a57dc71b548117c10d94bec70d8c3192",
    "reviewer-e": "7b48586f87fb4a3b8a6eb0b9b34b1b02c7947aac8711353457bd007ba252dd99",
    "reviewer-f": "2455ce5758d2cc06bd29cdeddb3191d0fae3ba6b2eb59583bf99942c533107c0",
}
EXPECTED_EVENTS = 21


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_key(path: Path):
    raw = path.read_bytes()
    digest = _sha256(raw)
    if digest != EXPECTED_KEY_SHA256:
        raise ValueError("restricted key differs from the frozen counterbalanced review")
    key = json.loads(raw)
    if (
        key.get("schema_version") != 2
        or key.get("restricted") is not True
        or key.get("experiment") != EXPERIMENT
        or key.get("reviewers") != list(REVIEWERS)
    ):
        raise ValueError("restricted key header differs from the counterbalanced schema")
    rows = key.get("rows")
    expected_count = EXPECTED_EVENTS * len(REVIEWERS)
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError("restricted key has the wrong fixed row count")
    by_id: dict[tuple[str, str], dict[str, Any]] = {}
    source_labels: dict[int, dict[str, str]] = {}
    reviewer_cells: set[tuple[str, int]] = set()
    cell_counts: Counter[tuple[int, str]] = Counter()
    reviewer_counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        reviewer, modality, review_id = (
            row.get("reviewer"),
            row.get("modality"),
            row.get("review_id"),
        )
        source_index, labels = row.get("source_index"), row.get("released_labels")
        if (
            reviewer not in REVIEWERS
            or modality not in MODALITIES
            or not review_id
            or not isinstance(source_index, int)
            or not 0 <= source_index < EXPECTED_EVENTS
            or not isinstance(labels, dict)
            or set(labels) != set(FIELDS)
        ):
            raise ValueError("restricted key contains an invalid row")
        if any(labels[field] not in LABELS[field] - {"cannot_assign"} for field in FIELDS):
            raise ValueError("restricted key contains an out-of-taxonomy released label")
        item_key = (reviewer, str(review_id))
        reviewer_cell = (reviewer, source_index)
        if item_key in by_id or reviewer_cell in reviewer_cells:
            raise ValueError("restricted key repeats a review ID or reviewer/event cell")
        by_id[item_key] = row
        reviewer_cells.add(reviewer_cell)
        cell_counts[(source_index, modality)] += 1
        reviewer_counts[(reviewer, modality)] += 1
        if source_index in source_labels and source_labels[source_index] != labels:
            raise ValueError("released labels disagree across conditions for one event")
        source_labels[source_index] = labels
    if set(source_labels) != set(range(EXPECTED_EVENTS)):
        raise ValueError("restricted key is missing source events")
    items_per_modality = EXPECTED_EVENTS // len(MODALITIES)
    if EXPECTED_EVENTS % len(MODALITIES) or any(
        reviewer_counts[(reviewer, modality)] != items_per_modality
        for reviewer in REVIEWERS
        for modality in MODALITIES
    ):
        raise ValueError("reviewer modality counts are not counterbalanced")
    if any(
        cell_counts[(event, modality)] != 2
        for event in range(EXPECTED_EVENTS)
        for modality in MODALITIES
    ):
        raise ValueError("every event/modality cell must have exactly two reviewers")
    if len(reviewer_cells) != EXPECTED_EVENTS * len(REVIEWERS):
        raise ValueError("reviewer assignment does not isolate each event to one condition")
    return key, by_id, digest


def _verify_package(
    package: Path, key_path: Path, key: dict[str, Any], by_id: dict[tuple[str, str], dict[str, Any]]
) -> str:
    manifest_path = package / "package-manifest.json"
    raw = manifest_path.read_bytes()
    digest = _sha256(raw)
    if digest != EXPECTED_PACKAGE_SHA256:
        raise ValueError("public package manifest differs from the frozen counterbalanced packet")
    manifest = json.loads(raw)
    if (
        manifest.get("status") != "BLINDED_COUNTERBALANCED_REVIEW_PACKAGE_READY"
        or manifest.get("experiment") != EXPERIMENT
        or manifest.get("reviewers") != list(REVIEWERS)
        or manifest.get("events") != EXPECTED_EVENTS
        or manifest.get("each_reviewer_sees_one_condition_per_event") is not True
        or manifest.get("independent_reviewers_per_event_modality") != 2
        or manifest.get("labels_visible_in_public_package") is not False
        or manifest.get("validation_or_test_opened") is not False
        or manifest.get("sealed_audit_opened") is not False
        or manifest.get("answer_key_sha256_restricted") != _file_sha256(key_path)
        or manifest.get("media_sha256") != key.get("media_sha256")
    ):
        raise ValueError("public manifest and restricted key do not bind the expected study")
    for reviewer in REVIEWERS:
        form = package / reviewer / "review.html"
        if not form.is_file() or _file_sha256(form) != EXPECTED_FORM_SHA256[reviewer]:
            raise ValueError("review form differs from the pinned counterbalanced form")
    expected_media = manifest["media_sha256"]
    if len(expected_media) != EXPECTED_EVENTS * len(REVIEWERS):
        raise ValueError("public manifest has the wrong number of reviewer media files")
    for (reviewer, review_id), row in by_id.items():
        suffix = "wav" if row["modality"] == "audio" else "mkv"
        relative = f"{reviewer}/media/{row['modality']}/{review_id}.{suffix}"
        path = (package / relative).resolve()
        if not path.is_relative_to(package.resolve()) or not path.is_file():
            raise ValueError("review media is missing or outside the package")
        if _file_sha256(path) != expected_media.get(relative):
            raise ValueError("review media hash differs from the pinned package")
    expected_paths = set()
    for (reviewer, review_id), row in by_id.items():
        suffix = "wav" if row["modality"] == "audio" else "mkv"
        expected_paths.add(f"{reviewer}/media/{row['modality']}/{review_id}.{suffix}")
    if set(expected_media) != expected_paths:
        raise ValueError("manifest includes missing or unkeyed reviewer media")
    return digest


def _load_responses(
    path: Path, reviewer: str, by_id: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("reviewer") != reviewer or not isinstance(payload.get("answers"), list):
        raise ValueError(f"{path.name} has the wrong reviewer or response schema")
    answers: dict[str, dict[str, Any]] = {}
    for answer in payload["answers"]:
        review_id, modality, fields = (
            answer.get("review_id"),
            answer.get("modality"),
            answer.get("fields"),
        )
        if not isinstance(review_id, str) or not review_id or review_id in answers:
            raise ValueError(f"{path.name} has a missing or duplicate review ID")
        row = by_id.get((reviewer, review_id))
        if row is None or row["modality"] != modality:
            raise ValueError(f"{path.name} contains an unknown ID or wrong condition")
        if not isinstance(fields, dict) or set(fields) != set(FIELDS):
            raise ValueError(f"{path.name} has missing or unexpected field judgments")
        normalized = {"modality": modality, "fields": {}}
        for field in FIELDS:
            value = fields[field]
            if not isinstance(value, dict) or set(value) != {
                "label",
                "observability",
                "confidence",
            }:
                raise ValueError(f"{path.name} has an invalid {field} response")
            try:
                confidence = int(value["confidence"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path.name} has invalid {field} confidence") from exc
            if (
                value["label"] not in LABELS[field]
                or value["observability"] not in OBSERVABILITY
                or confidence not in (1, 2, 3, 4)
            ):
                raise ValueError(f"{path.name} has an out-of-taxonomy {field} answer")
            normalized["fields"][field] = {
                "label": value["label"],
                "observability": value["observability"],
                "confidence": confidence,
            }
        answers[review_id] = normalized
    expected = {rid for name, rid in by_id if name == reviewer}
    if set(answers) != expected:
        raise ValueError(f"{path.name} is incomplete: expected 21 unique responses")
    return answers


def _agreement(first: list[str], second: list[str]) -> dict[str, Any]:
    n = len(first)
    if n != len(second) or not n:
        return {"n": n, "raw_agreement_rate": None, "cohen_kappa_nominal": None}
    categories = sorted(set(first) | set(second))
    count_a, count_b = Counter(first), Counter(second)
    observed_n = sum(a == b for a, b in zip(first, second, strict=True))
    observed = observed_n / n
    marginal = {label: (count_a[label] + count_b[label]) / (2 * n) for label in categories}
    expected = sum(probability * probability for probability in marginal.values())
    return {
        "n": n,
        "raw_agreement_n": observed_n,
        "raw_agreement_rate": observed,
        "fleiss_kappa_nominal": (observed - expected) / (1 - expected) if expected < 1 else None,
    }


def score_reviews(
    *, key_path: Path, package_dir: Path, response_paths: dict[str, Path]
) -> dict[str, Any]:
    key, by_id, key_hash = _load_key(key_path)
    if set(response_paths) != set(REVIEWERS):
        raise ValueError("exactly one response file is required for each of six reviewers")
    package_hash = _verify_package(package_dir, key_path, key, by_id)
    answers = {
        reviewer: _load_responses(response_paths[reviewer], reviewer, by_id)
        for reviewer in REVIEWERS
    }
    source_pairs: dict[tuple[int, str], list[tuple[str, str]]] = {}
    reviewer_summary = {reviewer: {} for reviewer in REVIEWERS}
    for reviewer in REVIEWERS:
        for modality in MODALITIES:
            reviewer_summary[reviewer][modality] = {}
    for (reviewer, review_id), row in by_id.items():
        source_pairs.setdefault((row["source_index"], row["modality"]), []).append(
            (reviewer, review_id)
        )
    for reviewer in REVIEWERS:
        for modality in MODALITIES:
            entries = [
                (rid, row)
                for (name, rid), row in by_id.items()
                if name == reviewer and row["modality"] == modality
            ]
            for field in FIELDS:
                predicted = [answers[reviewer][rid]["fields"][field] for rid, _row in entries]
                released = [row["released_labels"][field] for _rid, row in entries]
                exact = sum(
                    p["label"] == label for p, label in zip(predicted, released, strict=True)
                )
                confusion: dict[str, Counter[str]] = {}
                for prediction, target in zip(predicted, released, strict=True):
                    confusion.setdefault(target, Counter())[prediction["label"]] += 1
                obs_counts = Counter(p["observability"] for p in predicted)
                reviewer_summary[reviewer][modality][field] = {
                    "n": len(entries),
                    "released_label_agreement_n": exact,
                    "released_label_agreement_rate": exact / len(entries),
                    "cannot_assign_n": sum(p["label"] == "cannot_assign" for p in predicted),
                    "confusion_counts_by_released_label": {
                        target: dict(sorted(counts.items()))
                        for target, counts in sorted(confusion.items())
                    },
                    "observability_counts": dict(sorted(obs_counts.items())),
                    "mean_confidence": sum(p["confidence"] for p in predicted) / len(entries),
                }

    interrater: dict[str, Any] = {}
    adjudication = []
    for modality in MODALITIES:
        interrater[modality] = {}
        for field in FIELDS:
            labels_a, labels_b, obs_a, obs_b = [], [], [], []
            for event in range(EXPECTED_EVENTS):
                pair = source_pairs[(event, modality)]
                if len(pair) != 2:
                    raise ValueError("each event/modality cell must have exactly two responses")
                pair.sort()
                (r_a, id_a), (r_b, id_b) = pair
                a = answers[r_a][id_a]["fields"][field]
                b = answers[r_b][id_b]["fields"][field]
                labels_a.append(a["label"])
                labels_b.append(b["label"])
                obs_a.append(a["observability"])
                obs_b.append(b["observability"])
                if a["label"] != b["label"] or a["observability"] != b["observability"]:
                    adjudication.append(
                        {
                            "source_index": event,
                            "modality": modality,
                            "field": field,
                            "reviewer_a_id": id_a,
                            "reviewer_b_id": id_b,
                            "labels_disagree": a["label"] != b["label"],
                            "observability_disagree": a["observability"] != b["observability"],
                        }
                    )
            interrater[modality][field] = {
                "label": _agreement(labels_a, labels_b),
                "observability": _agreement(obs_a, obs_b),
            }
    return {
        "schema_version": 1,
        "status": "BLIND_REVIEW_SCORED_ADJUDICATION_REQUIRED"
        if adjudication
        else "BLIND_REVIEW_SCORED_NO_DISAGREEMENT",
        "restricted": True,
        "sample_scope": "21-event TRAIN-only convenience sample; not population representative",
        "reviewer_design": (
            "six reviewers; one condition per event per reviewer; two raters per event/condition"
        ),
        "key_sha256": key_hash,
        "package_manifest_sha256": package_hash,
        "reviewers": reviewer_summary,
        "interrater_agreement_by_modality_and_field": interrater,
        "items_requiring_adjudication": adjudication,
        "interpretation": (
            "Released-label agreement is descriptive, not proof of truth. This convenience sample "
            "cannot establish population label quality, audio-video necessity, model quality, "
            "or product performance. No reviewed item is admitted for fitting."
        ),
        "corpus_fit_admission": False,
        "training_or_checkpoint_changed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument(
        "--response",
        action="append",
        required=True,
        help="reviewer-id=path; provide exactly six distinct reviewers",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    responses = {}
    for spec in args.response:
        reviewer, separator, file_name = spec.partition("=")
        if not separator or reviewer not in REVIEWERS or reviewer in responses:
            raise ValueError("--response must uniquely specify reviewer-a through reviewer-f")
        responses[reviewer] = Path(file_name)
    report = score_reviews(key_path=args.key, package_dir=args.package, response_paths=responses)
    output_path, package_path = args.output.resolve(), args.package.resolve()
    if output_path == package_path or package_path in output_path.parents:
        raise ValueError("restricted score output must be outside the public review package")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": report["status"], "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
