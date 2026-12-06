from __future__ import annotations

import csv
import hashlib
import json

import pytest

from scripts.pretrained_reuse import score_snapshot_serengeti_fit_label_review as scorer

FIELDS = ["review_id", "task", "species", "answer", "confidence", "visibility", "notes"]


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _fixture(tmp_path, monkeypatch):
    packet = tmp_path / "packet"
    images = packet / "images"
    images.mkdir(parents=True)
    inputs = {"cohort": "a" * 64, "labels": "b" * 64}
    cases = []
    key_cases = []
    for review_id, task, species, target, expert in (
        ("R-001", "presence", "zebra", "yes", "no"),
        ("R-002", "count", "buffalo", "2", "2"),
    ):
        page_bytes = f"page:{review_id}".encode()
        (images / f"{review_id}.png").write_bytes(page_bytes)
        cases.append(
            {
                "review_id": review_id,
                "task": task,
                "species": species,
                "page_sha256": hashlib.sha256(page_bytes).hexdigest(),
                "page_bytes": len(page_bytes),
            }
        )
        key_cases.append(
            {
                "review_id": review_id,
                "task": task,
                "species": species,
                "case_type": "targeted_review" if review_id == "R-001" else "matched_control",
                "cohort_target": target,
                "expert_target": expert,
                "event_id": f"event-{review_id}",
                "site_id": f"site-{review_id}",
            }
        )
    manifest = {
        "status": "BLINDED_FIT_ONLY_REVIEW_PACKET",
        "source_labels_in_packet": False,
        "event_and_site_ids_in_packet": False,
        "validation_or_sealed_audit_used": False,
        "case_count": len(cases),
        "inputs_sha256": inputs,
        "cases": cases,
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
    (packet / "packet-manifest.json").write_bytes(manifest_bytes)
    key = {
        "status": "RESTRICTED_BLINDING_KEY_DO_NOT_SHOW_REVIEWERS",
        "inputs_sha256": inputs,
        "cases": key_cases,
    }
    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps(key), encoding="utf-8")
    monkeypatch.setattr(
        scorer,
        "EXPECTED_PACKET_MANIFEST_SHA256",
        hashlib.sha256(manifest_bytes).hexdigest(),
    )
    monkeypatch.setattr(
        scorer,
        "EXPECTED_ANSWER_KEY_SHA256",
        hashlib.sha256(key_path.read_bytes()).hexdigest(),
    )
    answers_one = [
        {
            "review_id": "R-001",
            "task": "presence",
            "species": "zebra",
            "answer": "yes",
            "confidence": "4",
            "visibility": "clear",
            "notes": "",
        },
        {
            "review_id": "R-002",
            "task": "count",
            "species": "buffalo",
            "answer": "2",
            "confidence": "5",
            "visibility": "clear",
            "notes": "",
        },
    ]
    answers_two = [dict(row) for row in answers_one]
    answers_two[0]["answer"] = "no"
    one = tmp_path / "reviewer-one.csv"
    two = tmp_path / "reviewer-two.csv"
    _write_csv(one, answers_one)
    _write_csv(two, answers_two)
    return packet, one, two, key_path


def test_scores_two_reviews_and_flags_disagreement_without_relabeling(tmp_path, monkeypatch):
    packet, one, two, key = _fixture(tmp_path, monkeypatch)

    result = scorer.score_review(packet, one, two, key)

    assert (
        result["status"] == "TARGETED_FIT_LABEL_REVIEW_ONLY_NOT_REPRESENTATIVE_OR_MODEL_EVALUATION"
    )
    assert result["reviewed_cases"] == 2
    assert result["inter_rater_agreement"]["answer"]["raw_agreement"] == 0.5
    assert result["requires_adjudication_review_ids"] == ["R-001"]
    assert all(case["training_label_changed"] is False for case in result["cases"])
    assert all("event_id" not in case and "site_id" not in case for case in result["cases"])


def test_incomplete_sheet_fails_before_restricted_key_is_opened(tmp_path, monkeypatch):
    packet, one, _two, _key = _fixture(tmp_path, monkeypatch)
    incomplete = tmp_path / "incomplete.csv"
    _write_csv(
        incomplete,
        [
            {
                "review_id": "R-001",
                "task": "presence",
                "species": "zebra",
                "answer": "yes",
                "confidence": "4",
                "visibility": "clear",
                "notes": "",
            },
        ],
    )

    with pytest.raises(ValueError, match="IDs, order, or row count"):
        scorer.score_review(packet, one, incomplete, tmp_path / "must-not-open.json")


def test_rejects_packet_page_mutation(tmp_path, monkeypatch):
    packet, one, two, key = _fixture(tmp_path, monkeypatch)
    (packet / "images" / "R-001.png").write_bytes(b"changed")

    with pytest.raises(ValueError, match="image hash mismatch"):
        scorer.score_review(packet, one, two, key)


def test_rejects_answer_key_bound_to_different_source_inputs(tmp_path, monkeypatch):
    packet, one, two, key_path = _fixture(tmp_path, monkeypatch)
    key = json.loads(key_path.read_text(encoding="utf-8"))
    key["inputs_sha256"]["cohort"] = "0" * 64
    key_path.write_text(json.dumps(key), encoding="utf-8")

    with pytest.raises(ValueError, match="answer key differs from the pinned"):
        scorer.score_review(packet, one, two, key_path)


def test_rejects_invalid_answers_and_same_reviewer_file(tmp_path, monkeypatch):
    packet, one, two, key = _fixture(tmp_path, monkeypatch)
    with one.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["answer"] = "maybe"
    _write_csv(one, rows)

    with pytest.raises(ValueError, match="missing or invalid answer"):
        scorer.score_review(packet, one, two, key)
    with pytest.raises(ValueError, match="two separate reviewer sheets"):
        scorer.score_review(packet, two, two, key)
