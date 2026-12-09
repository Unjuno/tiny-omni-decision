"""CPU integrity checks for the frozen LibriSpeech evaluation runner."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tiny_omni_decision.frozen_audio_evaluation import (
    four_choice_metric_summary as _metric_summary,
)
from tiny_omni_decision.frozen_audio_evaluation import (
    load_librispeech_other500_examples,
)
from tiny_omni_decision.frozen_audio_evaluation import (
    sha256_file as _sha256,
)


def _write_fixture(root: Path) -> None:
    options = ["wrong one", "correct", "wrong two", "wrong three"]
    examples = [
        {
            "id": f"1-10-{index:04d}.flac",
            "target_index": 1,
            "text": "correct",
            "options_by_condition": {
                "random_distractors": options,
                "hard_distractors": ["hard one", "correct", "hard two", "hard three"],
            },
        }
        for index in range(352)
    ]
    examples_path = root / "evaluation-examples.jsonl"
    examples_path.write_text(
        "".join(json.dumps(example) + "\n" for example in examples), encoding="utf-8"
    )
    manifest = {
        "status": "MATERIALIZED_DEVELOPMENT_EVALUATION_CANDIDATE",
        "evaluation_examples": {"sha256": _sha256(examples_path)},
        "scope": {"model_loaded": False, "sealed_audit_accessed": False},
    }
    (root / "materialization-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def test_load_examples_requires_hashed_paired_four_choice_inputs(tmp_path: Path) -> None:
    _write_fixture(tmp_path)

    manifest, examples = load_librispeech_other500_examples(tmp_path)

    assert manifest["scope"]["model_loaded"] is False
    assert len(examples) == 352
    assert examples[0]["options_by_condition"]["random_distractors"][1] == "correct"
    assert examples[0]["options_by_condition"]["hard_distractors"][1] == "correct"


def test_load_examples_rejects_mutated_hash_or_target_position(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    examples_path = tmp_path / "evaluation-examples.jsonl"
    rows = [
        json.loads(line)
        for line in examples_path.read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["options_by_condition"]["hard_distractors"][1] = "shifted target"
    examples_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="hash mismatch"):
        load_librispeech_other500_examples(tmp_path)

    manifest = json.loads((tmp_path / "materialization-manifest.json").read_text())
    manifest["evaluation_examples"]["sha256"] = _sha256(examples_path)
    (tmp_path / "materialization-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="target position"):
        load_librispeech_other500_examples(tmp_path)


def test_four_choice_metric_summary_uses_saved_probabilities() -> None:
    result = _metric_summary(
        [
            {"probabilities": [0.7, 0.1, 0.1, 0.1], "target_index": 0},
            {"probabilities": [0.1, 0.2, 0.6, 0.1], "target_index": 1},
        ]
    )

    assert result["count"] == 2
    assert result["accuracy"] == 0.5
    expected_nll = (-math.log(0.7) - math.log(0.2)) / 2
    assert result["nll"] == pytest.approx(expected_nll)
