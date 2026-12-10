from __future__ import annotations

import json
from pathlib import Path

import pytest

from tiny_omni_decision.fairplay_spatial import (
    build_quartet,
    build_split_rows,
    summarize_split_rows,
    target_for_transforms,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("audio_swapped", "video_reflected", "expected"),
    [(False, False, 1), (False, True, 0), (True, False, 0), (True, True, 1)],
)
def test_transform_parity_target(audio_swapped, video_reflected, expected):
    assert (
        target_for_transforms(
            audio_swapped=audio_swapped,
            video_reflected=video_reflected,
        )
        == expected
    )


def test_quartet_balances_each_exact_unimodal_input_across_both_labels():
    rows = build_quartet("000383", "train")
    summary = summarize_split_rows(rows)

    assert len(rows) == 4
    assert summary == {
        "groups": 1,
        "rows": 4,
        "unique_audio_assets": 1,
        "unique_video_assets": 1,
        "class_counts": {"0": 2, "1": 2},
        "each_unimodal_input_has_both_labels": True,
    }
    assert len({row["sample_id"] for row in rows}) == 4


def test_split_builder_keeps_every_transform_in_one_source_group():
    rows = build_split_rows(["000383", "001032"], "validation")
    assert len(rows) == 8
    assert {row["split"] for row in rows} == {"validation"}
    assert {row["group_id"] for row in rows} == {"fairplay:000383", "fairplay:001032"}
    assert all(row["options"] == ["different", "same"] for row in rows)


@pytest.mark.parametrize("split", ["test", "audit", "unknown"])
def test_sealed_or_unknown_split_is_rejected(split):
    with pytest.raises(ValueError, match="only train and validation"):
        build_quartet("000383", split)


def test_duplicate_source_clip_is_rejected():
    with pytest.raises(ValueError, match="duplicate clip IDs"):
        build_split_rows(["000383", "000383"], "train")


def test_preflight_manifest_keeps_small_validation_and_unknown_groups_explicit():
    path = (
        ROOT
        / "manifests/pretrained_reuse/fairplay-spatial-quartet-preflight-20261210.json"
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["status"] == "PREFLIGHT_ONLY_NOT_ADMITTED_FOR_QUALITY_CLAIMS"
    assert manifest["train"]["groups"] == 1497
    assert manifest["train"]["rows"] == 5988
    assert manifest["validation"]["groups"] == 187
    assert manifest["validation"]["rows"] == 748
    assert manifest["validation"]["class_counts"] == {"0": 374, "1": 374}
    assert manifest["split_integrity"]["performer_or_session_disjointness"] == "UNKNOWN"
    assert (
        manifest["split_integrity"]["audio_video_alignment"]
        == "publisher describes pairs as roughly aligned; exact temporal alignment is unverified"
    )
    assert manifest["remaining_gates"]["validation_group_count_below_provisional_200"] is True
    assert (
        manifest["remaining_gates"]["stereo_preserving_audio_runtime"]
        == "not implemented or evaluated"
    )
    assert manifest["remaining_gates"]["model_quality"] == "not evaluated"
    assert manifest["access"]["test_media_or_labels_accessed"] is False
    assert manifest["access"]["model_or_gpu_used"] is False

def test_encoder_sensitivity_manifest_is_train_only_and_avoids_quality_claims():
    path = ROOT / "manifests/pretrained_reuse/fairplay-spatial-encoder-sensitivity-20261210.json"
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))

    assert manifest["status"] == "TRAIN_ONLY_FEATURE_SENSITIVITY_PREFLIGHT_NOT_QUALITY_EVIDENCE"
    assert manifest["sample_ids"] == ["000383", "001032", "001289"]
    assert manifest["access"]["validation_or_test_media_opened"] is False
    assert manifest["access"]["sealed_audit_opened"] is False
    assert manifest["access"]["training"] is False
    assert manifest["access"]["gpu_used"] is False
    assert manifest["interpretation"]["supports_preserving_stereo_order"] is True
    assert manifest["interpretation"]["supports_preserving_video_spatial_tokens"] is True
    assert manifest["interpretation"]["supports_branch_specialization_claim"] is False
    assert manifest["interpretation"]["supports_accuracy_or_calibration_claim"] is False
    assert all(manifest["audio_encoder"]["ordered_swap_delta_l2"])
    assert all(manifest["audio_encoder"]["mean_pooled_features_equal_after_swap"])
    assert min(manifest["video_encoder"]["spatial_token_cosine_same_coordinates"]) < 0.82
    assert max(manifest["video_encoder"]["global_mean_cosine_original_vs_reflected"]) > 0.999
