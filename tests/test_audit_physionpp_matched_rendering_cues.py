import numpy as np
import pytest

from scripts.audit_physionpp_matched_rendering_cues import (
    FEATURE_NAMES,
    SAMPLED_FRAMES,
    _clip_features,
    audit_pairs,
)


def _row(sample_id: str, target: str, group: str) -> dict:
    return {
        "id": sample_id,
        "split": "train",
        "target": target,
        "source_asset_group_id": group,
        "source_record_id": "readout_data_v1/test_scenario/test#0001",
        "media": [],
    }


def test_clip_features_are_finite_and_cover_declared_fields():
    frame = np.full((8, 8, 3), 127, dtype=np.uint8)
    result = _clip_features([frame] * SAMPLED_FRAMES)
    assert set(result) == set(FEATURE_NAMES)
    assert all(np.isfinite(value) for value in result.values())
    assert result["mean_temporal_abs_delta"] == 0
    assert result["temporal_changed_pixel_fraction"] == 0


def test_clip_features_reject_wrong_frame_count():
    with pytest.raises(ValueError, match="expected 32 frames"):
        _clip_features([np.zeros((8, 8, 3), dtype=np.uint8)])


def test_pairs_refuse_non_train_ids_before_media_access(tmp_path):
    train = [_row("no", "No", "g0"), _row("yes", "No", "g1")]
    pair = [
        {"pair_id": "p", "no_sample_id": "no", "yes_sample_id": "yes", "scenario": "test_scenario"}
    ]
    with pytest.raises(ValueError, match="pair labels"):
        audit_pairs(train, pair, tmp_path)


def test_pairs_refuse_same_source_asset_group_before_media_access(tmp_path):
    train = [_row("no", "No", "g0"), _row("yes", "Yes", "g0")]
    pair = [
        {"pair_id": "p", "no_sample_id": "no", "yes_sample_id": "yes", "scenario": "test_scenario"}
    ]
    with pytest.raises(ValueError, match="reuses source asset group"):
        audit_pairs(train, pair, tmp_path)


def test_pairs_refuse_validation_rows(tmp_path):
    train = [_row("no", "No", "g0"), _row("yes", "Yes", "g1")]
    train[1]["split"] = "validation"
    pair = [
        {"pair_id": "p", "no_sample_id": "no", "yes_sample_id": "yes", "scenario": "test_scenario"}
    ]
    with pytest.raises(ValueError, match="train-only"):
        audit_pairs(train, pair, tmp_path)


def test_pairs_verify_exact_source_factors_before_media_access(tmp_path):
    train = [_row("no", "No", "g0"), _row("yes", "Yes", "g1")]
    pair = [
        {
            "pair_id": "p",
            "no_sample_id": "no",
            "yes_sample_id": "yes",
            "scenario": "test_scenario",
            "factors": [["target", "different"]],
        }
    ]
    with pytest.raises(ValueError, match="source factors"):
        audit_pairs(train, pair, tmp_path)
