from __future__ import annotations

import json
from pathlib import Path

import pytest

try:
    import torch
except ImportError:
    pytest.skip("requires the optional ML dependency", allow_module_level=True)

from scripts.pretrained_reuse.extract_cater_position_targets import (
    _ordered_ids_match,
    verify_shard_matches_crc_verified_reference,
)
from scripts.pretrained_reuse.train_cater_dinov2_count_readouts import CountReadout
from scripts.pretrained_reuse.train_cater_position_auxiliary import (
    PositionAuxiliaryReadout,
    _visible_smooth_l1,
)


def test_position_readout_preserves_seeded_decision_initialization() -> None:
    torch.manual_seed(17)
    decision_only = CountReadout("lstm")
    torch.manual_seed(17)
    multitask = PositionAuxiliaryReadout()

    for name, value in decision_only.state_dict().items():
        assert torch.equal(value, multitask.decision.state_dict()[name])


def test_position_readout_shapes_and_both_losses_reach_shared_lstm() -> None:
    torch.manual_seed(17)
    model = PositionAuxiliaryReadout()
    sequence = torch.randn(4, 7, 384)
    logits, positions = model(sequence)
    labels = torch.tensor([4, 5, 6, 7])
    target_positions = torch.randn(4, 10, 3)
    visibility = torch.ones(4, 10, dtype=torch.bool)
    decision_loss = torch.nn.functional.cross_entropy(logits, labels)
    position_loss = _visible_smooth_l1(positions, target_positions, visibility)
    (decision_loss + position_loss).backward()

    assert logits.shape == (4, 11)
    assert positions.shape == (4, 10, 3)
    assert model.decision.temporal.weight_ih_l0.grad is not None
    assert model.position_head.weight.grad is not None


def test_invisible_objects_do_not_contribute_to_position_loss() -> None:
    prediction = torch.zeros(2, 3, 3)
    target = torch.zeros_like(prediction)
    visible = torch.tensor([[True, False, False], [True, False, False]])
    reference = _visible_smooth_l1(prediction, target, visible)
    target[:, 1:] = 1000

    assert torch.equal(reference, _visible_smooth_l1(prediction, target, visible))


def test_prior_tfrecord_crc_can_only_be_reused_for_identical_generation_and_hashes() -> None:
    current = {
        "generation": "g1",
        "compressed_bytes": 42,
        "compressed_md5_base64": "md5",
        "compressed_sha256": "sha",
        "records": 3,
    }
    prior = {**current, "tfrecord_crc32c_verified": True}

    verify_shard_matches_crc_verified_reference(current, prior)

    with pytest.raises(ValueError, match="CRC32C"):
        verify_shard_matches_crc_verified_reference(
            current, {**prior, "tfrecord_crc32c_verified": False}
        )
    with pytest.raises(ValueError, match="generation"):
        verify_shard_matches_crc_verified_reference(
            current, {**prior, "generation": "different"}
        )


def test_id_order_gate_accepts_windows_newlines_but_rejects_reordered_ids() -> None:
    windows_ids = b"video-a\r\nvideo-b\r\n"

    assert _ordered_ids_match(["video-a", "video-b"], windows_ids)
    assert not _ordered_ids_match(["video-b", "video-a"], windows_ids)


def test_position_auxiliary_results_manifest_keeps_claims_narrow() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads(
        (root / "manifests/pretrained_reuse/cater-position-auxiliary-20261209.json")
        .read_text(encoding="utf-8")
    )

    assert manifest["status"].startswith("COMPLETED_")
    assert manifest["source"]["train_validation_exact_video_overlap"] == 0
    assert manifest["source"]["official_test_payload_accessed"] is False
    assert manifest["source"]["sealed_audit_loaded"] is False
    comparison = manifest["comparison"]
    assert comparison["candidate_best"]["nll"] < comparison["baseline"]["nll"]
    accuracy_interval = comparison["paired_video_bootstrap"][
        "accuracy_difference_candidate_minus_baseline"
    ]["ci95_percentile"]
    assert accuracy_interval[0] < 0 < accuracy_interval[1]
    assert comparison["architecture_adopted"] is False
