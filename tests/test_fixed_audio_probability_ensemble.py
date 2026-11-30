from __future__ import annotations

import pytest

from scripts.pretrained_reuse.analyze_fixed_audio_probability_ensemble import combine_paired_rows


def _row(target_index: int = 1) -> dict[str, object]:
    return {
        "speaker_id": "speaker",
        "chapter_id": "chapter",
        "target_index": target_index,
        "options": ["a", "b", "c", "d"],
        "probabilities": [0.1, 0.4, 0.2, 0.3],
    }


def test_fixed_probability_mean_is_arithmetic_and_preserves_pair_identity() -> None:
    left = {f"id-{i}": _row() for i in range(1_938)}
    right = {f"id-{i}": _row() for i in range(1_938)}
    right["id-0"]["probabilities"] = [0.4, 0.1, 0.2, 0.3]

    result = combine_paired_rows(left, right)

    assert result["id-0"]["probabilities"] == pytest.approx([0.25, 0.25, 0.2, 0.3])
    assert result["id-0"]["prediction_index"] == 3


@pytest.mark.parametrize("mismatch", ["speaker_id", "chapter_id", "target_index", "options"])
def test_fixed_probability_mean_rejects_mismatched_pairs(mismatch: str) -> None:
    left = {f"id-{i}": _row() for i in range(1_938)}
    right = {f"id-{i}": _row() for i in range(1_938)}
    right["id-0"][mismatch] = "wrong"

    with pytest.raises(ValueError, match=mismatch):
        combine_paired_rows(left, right)
