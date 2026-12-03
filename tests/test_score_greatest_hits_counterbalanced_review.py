from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from scripts.package_greatest_hits_counterbalanced_review import REVIEWERS, assignments
from scripts.pretrained_reuse import score_greatest_hits_counterbalanced_review as scoring


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(scoring, "EXPECTED_EVENTS", 3)
    tmp_path.mkdir(parents=True, exist_ok=True)
    source_rows = [
        {"parent": f"event-{i}", "event_row": i, "released_labels": ["wood", "hit", "static"]}
        for i in range(3)
    ]
    iter_ids = iter(f"opaque-{i:03d}" for i in range(18))
    public, restricted = assignments(source_rows, id_factory=lambda _n: next(iter_ids))
    package = tmp_path / "package"
    package.mkdir()
    media_hashes = {}
    key_rows = []
    response_payloads = {reviewer: {"reviewer": reviewer, "answers": []} for reviewer in REVIEWERS}
    for reviewer, rows in public.items():
        root = package / reviewer
        root.mkdir()
        (root / "review.html").write_text(f"form-{reviewer}", encoding="utf-8")
        for row in rows:
            relative = f"{reviewer}/{row['media_file']}"
            media = package / relative
            media.parent.mkdir(parents=True, exist_ok=True)
            media.write_bytes(relative.encode())
            media_hashes[relative] = hashlib.sha256(media.read_bytes()).hexdigest()
            key_row = next(
                x
                for x in restricted
                if x["reviewer"] == reviewer and x["review_id"] == row["review_id"]
            )
            key_rows.append(key_row)
            fields = {
                field: {"label": label, "observability": "clear", "confidence": 4}
                for field, label in key_row["released_labels"].items()
            }
            response_payloads[reviewer]["answers"].append(
                {
                    "review_id": row["review_id"],
                    "modality": row["modality"],
                    "fields": fields,
                    "notes": "",
                }
            )
    key_path = tmp_path / "restricted" / "answer-key.json"
    key_path.parent.mkdir()
    key = {
        "schema_version": 2,
        "experiment": scoring.EXPERIMENT,
        "restricted": True,
        "reviewers": list(REVIEWERS),
        "rows": key_rows,
        "media_sha256": media_hashes,
    }
    key_path.write_text(json.dumps(key), encoding="utf-8")
    monkeypatch.setattr(scoring, "EXPECTED_KEY_SHA256", scoring._file_sha256(key_path))
    monkeypatch.setattr(
        scoring,
        "EXPECTED_FORM_SHA256",
        {
            reviewer: scoring._file_sha256(package / reviewer / "review.html")
            for reviewer in REVIEWERS
        },
    )
    manifest = {
        "status": "BLINDED_COUNTERBALANCED_REVIEW_PACKAGE_READY",
        "experiment": scoring.EXPERIMENT,
        "reviewers": list(REVIEWERS),
        "events": 3,
        "each_reviewer_sees_one_condition_per_event": True,
        "independent_reviewers_per_event_modality": 2,
        "labels_visible_in_public_package": False,
        "validation_or_test_opened": False,
        "sealed_audit_opened": False,
        "answer_key_sha256_restricted": scoring._file_sha256(key_path),
        "media_sha256": media_hashes,
    }
    (package / "package-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        scoring, "EXPECTED_PACKAGE_SHA256", scoring._file_sha256(package / "package-manifest.json")
    )
    response_paths = {}
    for reviewer, payload in response_payloads.items():
        path = tmp_path / f"{reviewer}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        response_paths[reviewer] = path
    return key_path, package, response_paths


def test_scores_complete_counterbalanced_reviews_by_modality_and_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, package, responses = _fixture(tmp_path, monkeypatch)

    report = scoring.score_reviews(key_path=key, package_dir=package, response_paths=responses)

    assert report["status"] == "BLIND_REVIEW_SCORED_NO_DISAGREEMENT"
    assert report["reviewers"]["reviewer-a"]["audio"]["material"]["n"] == 1
    assert (
        report["reviewers"]["reviewer-a"]["audio"]["material"][
            "confusion_counts_by_released_label"
        ]["wood"]["wood"]
        == 1
    )
    assert (
        report["interrater_agreement_by_modality_and_field"]["audio"]["action"]["label"]["n"] == 3
    )
    audio_action = report["interrater_agreement_by_modality_and_field"]["audio"]["action"]["label"]
    assert audio_action["raw_agreement_rate"] == 1
    assert audio_action["fleiss_kappa_nominal"] is None
    assert (
        report["interrater_agreement_by_modality_and_field"]["video"]["reaction"]["observability"][
            "raw_agreement_rate"
        ]
        == 1
    )
    assert report["corpus_fit_admission"] is False
    assert "not proof of truth" in report["interpretation"]


def test_rejects_missing_response_and_wrong_condition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, package, responses = _fixture(tmp_path, monkeypatch)
    del responses["reviewer-f"]
    with pytest.raises(ValueError, match="exactly one response file"):
        scoring.score_reviews(key_path=key, package_dir=package, response_paths=responses)

    key, package, responses = _fixture(tmp_path / "wrong-condition", monkeypatch)
    payload = json.loads(responses["reviewer-a"].read_text(encoding="utf-8"))
    payload["answers"][0]["modality"] = "video"
    responses["reviewer-a"].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown ID or wrong condition"):
        scoring.score_reviews(key_path=key, package_dir=package, response_paths=responses)


def test_rejects_tampered_media_and_incomplete_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, package, responses = _fixture(tmp_path, monkeypatch)
    media = next((package / "reviewer-a" / "media").rglob("*.wav"))
    media.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="media hash"):
        scoring.score_reviews(key_path=key, package_dir=package, response_paths=responses)

    key, package, responses = _fixture(tmp_path / "incomplete", monkeypatch)
    payload = json.loads(responses["reviewer-a"].read_text(encoding="utf-8"))
    payload["answers"].pop()
    responses["reviewer-a"].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        scoring.score_reviews(key_path=key, package_dir=package, response_paths=responses)


def test_cli_protects_public_package_and_existing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, package, responses = _fixture(tmp_path, monkeypatch)
    argv = ["score.py", "--key", str(key), "--package", str(package)]
    for reviewer, path in responses.items():
        argv.extend(["--response", f"{reviewer}={path}"])
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(package / "report.json")])
    with pytest.raises(ValueError, match="outside the public review package"):
        scoring.main()

    existing = tmp_path / "restricted.json"
    existing.write_text("protected", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(existing)])
    with pytest.raises(FileExistsError):
        scoring.main()
    assert existing.read_text(encoding="utf-8") == "protected"
