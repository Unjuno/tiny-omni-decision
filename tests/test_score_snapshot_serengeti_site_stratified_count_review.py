from __future__ import annotations

import csv
import hashlib
import json

import pytest

from scripts.pretrained_reuse import score_snapshot_serengeti_site_stratified_count_review as scorer

FIELDS = ["review_id", "task", "species", "answer", "confidence", "visibility", "notes"]


def _write_sheet(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _fixture(tmp_path, monkeypatch):
    packet = tmp_path / "packet"
    images = packet / "images"
    images.mkdir(parents=True)
    inputs = {"consensus": "a" * 64, "split": "b" * 64}
    public_cases = []
    key_cases = []
    reviewer_rows = []
    for index in range(1, 224):
        review_id = f"C-{index:03d}"
        page = f"page:{review_id}".encode()
        (images / f"{review_id}.png").write_bytes(page)
        public_cases.append(
            {
                "review_id": review_id,
                "task": "count",
                "species": "zebra",
                "page_sha256": hashlib.sha256(page).hexdigest(),
                "page_bytes": len(page),
            }
        )
        key_cases.append(
            {
                "review_id": review_id,
                "task": "count",
                "species": "zebra",
                "consensus_count_bin": "1",
                "event_id": f"event-{index}",
                "site_id": f"site-{index}",
            }
        )
        reviewer_rows.append(
            {
                "review_id": review_id,
                "task": "count",
                "species": "zebra",
                "answer": "uncertain" if index == 1 else "1",
                "confidence": "3",
                "visibility": "partial" if index == 1 else "clear",
                "notes": "",
            }
        )
    manifest = {
        "status": "BLINDED_FIT_ONLY_SITE_STRATIFIED_COUNT_REVIEW",
        "source_labels_in_packet": False,
        "event_and_site_ids_in_packet": False,
        "validation_or_sealed_audit_used": False,
        "case_count": 223,
        "inputs_sha256": inputs,
        "cases": public_cases,
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
    (packet / "packet-manifest.json").write_bytes(manifest_bytes)
    key = {
        "status": "RESTRICTED_BLINDING_KEY_DO_NOT_SHOW_REVIEWERS",
        "inputs_sha256": inputs,
        "cases": key_cases,
    }
    key_path = tmp_path / "key.json"
    key_bytes = json.dumps(key).encode()
    key_path.write_bytes(key_bytes)
    monkeypatch.setattr(
        scorer,
        "EXPECTED_PACKET_SHA256",
        hashlib.sha256(manifest_bytes).hexdigest(),
    )
    monkeypatch.setattr(scorer, "EXPECTED_KEY_SHA256", hashlib.sha256(key_bytes).hexdigest())
    one, two = tmp_path / "reviewer-one.csv", tmp_path / "reviewer-two.csv"
    _write_sheet(one, reviewer_rows)
    _write_sheet(two, [dict(row) for row in reviewer_rows])
    return packet, one, two, key_path


def test_scores_reviews_and_never_changes_training_targets(tmp_path, monkeypatch):
    packet, one, two, key = _fixture(tmp_path, monkeypatch)

    result = scorer.score_review(packet, one, two, key)

    assert result["reviewed_cases"] == 223
    assert result["inter_rater_answer_agreement"]["n"] == 223
    assert result["inter_rater_answer_agreement"]["raw_agreement"] == 1.0
    assert result["requires_adjudication_review_ids"] == ["C-001"]
    assert all(case["training_label_changed"] is False for case in result["cases"])
    assert all("event_id" not in case and "site_id" not in case for case in result["cases"])
    assert result["consensus_exact_match_by_source_count_bin"]["1"]["both_exact_rate"] < 1.0


def test_incomplete_sheets_fail_before_opening_restricted_key(tmp_path, monkeypatch):
    packet, one, _two, _key = _fixture(tmp_path, monkeypatch)
    incomplete = tmp_path / "incomplete.csv"
    _write_sheet(incomplete, [])

    with pytest.raises(ValueError, match="IDs, order, or row count"):
        scorer.score_review(packet, one, incomplete, tmp_path / "must-not-open-key.json")


def test_mutated_page_fails_before_key_read(tmp_path, monkeypatch):
    packet, one, two, _key = _fixture(tmp_path, monkeypatch)
    page = packet / "images" / "C-001.png"
    page.write_bytes(b"!" * page.stat().st_size)

    with pytest.raises(ValueError, match="page hash mismatch"):
        scorer.score_review(packet, one, two, tmp_path / "must-not-open-key.json")


def test_rejects_permanent_invalid_answer_and_same_reviewer_file(tmp_path, monkeypatch):
    packet, one, two, key = _fixture(tmp_path, monkeypatch)
    with one.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["answer"] = "maybe"
    _write_sheet(one, rows)

    with pytest.raises(ValueError, match="missing or invalid count answer"):
        scorer.score_review(packet, one, two, key)
    with pytest.raises(ValueError, match="two separate reviewer sheets"):
        scorer.score_review(packet, two, two, key)
