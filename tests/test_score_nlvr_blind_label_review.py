from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from scripts.pretrained_reuse import score_nlvr_blind_label_review as scorer


def _fixture(root: Path) -> tuple[Path, Path, Path, Path, Path]:
    reviewer_dir = root / "reviewers"
    reviewer_dir.mkdir()
    page_paths = {}
    ids = {"A": ["a-one", "a-two"], "B": ["b-one", "b-two"]}
    for reviewer, item_ids in ids.items():
        path = reviewer_dir / f"reviewer-{reviewer}.html"
        path.write_text(
            "".join(f'<article data-id="{item_id}"></article>' for item_id in item_ids),
            encoding="utf-8",
        )
        page_paths[reviewer] = path
    key_rows = [
        {
            "source_sample_id": "10-0",
            "source_component_id": "10",
            "publisher_final_label": "true",
            "reviewer_ids": {"A": "a-one", "B": "b-one"},
        },
        {
            "source_sample_id": "20-3",
            "source_component_id": "20",
            "publisher_final_label": "false",
            "reviewer_ids": {"A": "a-two", "B": "b-two"},
        },
    ]
    key = {
        "format": "nlvr_blind_label_review_restricted_key_v1",
        "source_revision": "pinned",
        "sample_seed": 20261205,
        "rows": key_rows,
    }
    key_path = root / "restricted-key.json"
    key_bytes = (json.dumps(key, sort_keys=True, indent=2) + "\n").encode()
    key_path.write_bytes(key_bytes)
    receipt = {
        "format": "nlvr_blind_label_review_package_v1",
        "items": 2,
        "reviewer_files_sha256": {
            reviewer: hashlib.sha256(path.read_bytes()).hexdigest()
            for reviewer, path in page_paths.items()
        },
        "restricted_key_sha256": hashlib.sha256(key_bytes).hexdigest(),
    }
    (reviewer_dir / "reviewer-package-receipt.json").write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    a_path, b_path, output = root / "a.csv", root / "b.csv", root / "score.json"
    return reviewer_dir, a_path, b_path, key_path, output


def _write_csv(path: Path, ids: list[str], judgments: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=scorer.RESPONSE_COLUMNS)
        writer.writeheader()
        for item_id, judgment in zip(ids, judgments, strict=True):
            writer.writerow(
                {"review_id": item_id, "judgment": judgment, "confidence": "high", "note": ""}
            )


def test_incomplete_responses_fail_before_restricted_key_is_opened(tmp_path: Path) -> None:
    reviewer_dir, a_path, b_path, key_path, output = _fixture(tmp_path)
    _write_csv(a_path, ["a-one"], ["true"])
    _write_csv(b_path, ["b-one", "b-two"], ["true", "false"])
    key_path.unlink()

    with pytest.raises(ValueError, match="not complete"):
        scorer.score_reviews(reviewer_dir, a_path, b_path, key_path, output)
    assert not output.exists()


def test_scores_completed_reviews_without_changing_source_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reviewer_dir, a_path, b_path, key_path, output = _fixture(tmp_path)
    monkeypatch.setattr(scorer, "BOOTSTRAP_REPLICATES", 100)
    _write_csv(a_path, ["a-one", "a-two"], ["true", "true"])
    _write_csv(b_path, ["b-one", "b-two"], ["true", "false"])

    result = scorer.score_reviews(reviewer_dir, a_path, b_path, key_path, output)

    assert result["reviewer_a"]["agreement_with_publisher_final_label_when_determinate"] == 0.5
    assert result["reviewer_b"]["agreement_with_publisher_final_label_when_determinate"] == 1.0
    assert result["inter_reviewer"]["raw_agreement"] == 0.5
    assert result["inter_reviewer"]["cohen_kappa_three_class"] == 0.0
    assert result["publisher_labels_changed"] is False
    assert output.is_file()
