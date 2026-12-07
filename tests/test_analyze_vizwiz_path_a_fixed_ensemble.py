from __future__ import annotations

import numpy as np
import pytest

from scripts.analyze_vizwiz_path_a_fixed_ensemble import (
    CONDITIONS,
    fixed_equal_probability_ensemble,
)


def _rows(condition: str, *, image_hash: str | None) -> list[dict[str, object]]:
    return [
        {
            "condition": condition,
            "row_index": index,
            "question_group_sha256": f"group-{index}",
            "target": "answerable" if index % 2 else "unanswerable",
            "option_order": ["unanswerable", "answerable"],
            "image_asset_sha256": image_hash,
        }
        for index in range(4)
    ]


def _predictions() -> dict[str, tuple[list[dict[str, object]], np.ndarray, np.ndarray]]:
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)
    probabilities = {
        "text_only": np.asarray([[0.8, 0.2], [0.4, 0.6], [0.7, 0.3], [0.3, 0.7]]),
        "image_only": np.asarray([[0.6, 0.4], [0.2, 0.8], [0.9, 0.1], [0.4, 0.6]]),
        "paired": np.asarray([[0.7, 0.3], [0.3, 0.7], [0.8, 0.2], [0.2, 0.8]]),
    }
    return {
        "text_only": (_rows("text_only", image_hash=None), probabilities["text_only"], targets),
        "image_only": (
            _rows("image_only", image_hash="same"),
            probabilities["image_only"],
            targets,
        ),
        "paired": (_rows("paired", image_hash="same"), probabilities["paired"], targets),
    }


def test_equal_probability_ensemble_averages_all_three_fixed_conditions() -> None:
    _, result, _ = fixed_equal_probability_ensemble(_predictions())
    expected = np.mean(
        np.stack([_predictions()[condition][1] for condition in CONDITIONS]), axis=0
    )
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(result.sum(axis=1), 1.0)


def test_ensemble_rejects_mismatched_row_identity_or_option_order() -> None:
    predictions = _predictions()
    predictions["image_only"][0][0]["row_index"] = 99
    with pytest.raises(ValueError, match="row IDs, target, or option order"):
        fixed_equal_probability_ensemble(predictions)


def test_ensemble_rejects_mismatched_image_assets() -> None:
    predictions = _predictions()
    predictions["paired"][0][0]["image_asset_sha256"] = "different"
    with pytest.raises(ValueError, match="different image assets"):
        fixed_equal_probability_ensemble(predictions)


def test_ensemble_rejects_different_target_or_wrong_order() -> None:
    predictions = _predictions()
    predictions["paired"][0][1]["target"] = "unanswerable"
    with pytest.raises(ValueError, match="row IDs, target, or option order"):
        fixed_equal_probability_ensemble(predictions)

    predictions = _predictions()
    predictions["paired"][0][0]["option_order"] = ["answerable", "unanswerable"]
    with pytest.raises(ValueError, match="option order mismatch"):
        fixed_equal_probability_ensemble(predictions)
