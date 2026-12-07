from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from scripts.compare_vizwiz_crowd_soft_target import compare_runs


def _write_run(path, *, feature_hash: str, soft: bool, rows: list[dict]) -> None:
    path.mkdir()
    result = {
        "feature_metadata_sha256": feature_hash,
        "modes": ["paired"],
        "variants": {"paired": {"best_epoch": 2}},
    }
    if soft:
        result["target_policy"] = "crowd_vote_soft"
    (path / "result.json").write_text(json.dumps(result), encoding="utf-8")
    with (path / "paired-validation-predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def test_compare_requires_same_aligned_ids_and_reports_soft_vote_metrics(tmp_path) -> None:
    features = tmp_path / "features"
    features.mkdir()
    meta = features / "feature-metadata.json"
    meta.write_text("{}", encoding="utf-8")
    feature_hash = hashlib.sha256(meta.read_bytes()).hexdigest()
    targets = np.asarray([0, 1, 0], dtype=np.int64)
    votes = np.asarray([10, 0, 6], dtype=np.int8)
    groups = np.asarray(["g1", "g2", "g3"])
    np.savez_compressed(
        features / "validation-rows.npz",
        target=targets,
        crowd_unanswerable_votes=votes,
        question_group_sha256=groups,
    )
    baseline_probs = [[0.8, 0.2], [0.2, 0.8], [0.6, 0.4]]
    candidate_probs = [[0.9, 0.1], [0.1, 0.9], [0.6, 0.4]]
    def rows(probabilities: list[list[float]]) -> list[dict]:
        return [
            {
                "row_index": index,
                "question_group_sha256": group,
                "target": "answerable" if targets[index] else "unanswerable",
                "probabilities": probability,
            }
            for index, (group, probability) in enumerate(zip(groups, probabilities, strict=True))
        ]

    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    _write_run(baseline, feature_hash=feature_hash, soft=False, rows=rows(baseline_probs))
    _write_run(candidate, feature_hash=feature_hash, soft=True, rows=rows(candidate_probs))
    result = compare_runs(
        baseline_dir=baseline,
        candidate_dir=candidate,
        feature_dir=features,
        output_path=tmp_path / "analysis.json",
    )

    assert result["validation_rows"] == 3
    candidate_brier = result["candidate"]["metrics"]["crowd_vote_brier"]
    baseline_brier = result["baseline"]["metrics"]["crowd_vote_brier"]
    assert candidate_brier < baseline_brier
    assert result["paired_group_bootstrap"]["group_count"] == 3


def test_compare_rejects_validation_row_mismatch(tmp_path) -> None:
    features = tmp_path / "features"
    features.mkdir()
    meta = features / "feature-metadata.json"
    meta.write_text("{}", encoding="utf-8")
    feature_hash = hashlib.sha256(meta.read_bytes()).hexdigest()
    np.savez_compressed(
        features / "validation-rows.npz",
        target=np.asarray([1]),
        crowd_unanswerable_votes=np.asarray([0], dtype=np.int8),
        question_group_sha256=np.asarray(["g1"]),
    )
    row = {
        "row_index": 0,
        "question_group_sha256": "wrong-group",
        "target": "answerable",
        "probabilities": [0.2, 0.8],
    }
    _write_run(tmp_path / "baseline", feature_hash=feature_hash, soft=False, rows=[row])
    _write_run(tmp_path / "candidate", feature_hash=feature_hash, soft=True, rows=[row])

    with pytest.raises(ValueError, match="alignment mismatch"):
        compare_runs(
            baseline_dir=tmp_path / "baseline",
            candidate_dir=tmp_path / "candidate",
            feature_dir=features,
            output_path=tmp_path / "analysis.json",
        )
