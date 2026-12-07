from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from scripts.pretrained_reuse.audit_robocasa365_action_label_support import audit_action_labels


def _write_cache(tmp_path, *, mismatch_hash: bool = False):
    features = tmp_path / "features.npz"
    metadata_path = tmp_path / "metadata.json"
    np.savez(
        features,
        train_actions=np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        train_task_indices=np.asarray([0, 0, 0]),
        train_episode_ids=np.asarray(["ep1", "ep1", "ep2"]),
        train_group_ids=np.asarray(["g1", "g1", "g2"]),
        train_query_frames=np.asarray([10, 20, 10]),
        train_sample_ids=np.asarray(["a", "b", "c"]),
        validation_actions=np.asarray([[1.0, 0.0], [0.5, 0.0]], dtype=np.float32),
        validation_task_indices=np.asarray([0, 0]),
        validation_episode_ids=np.asarray(["vep1", "vep2"]),
        validation_group_ids=np.asarray(["vg1", "vg2"]),
        validation_query_frames=np.asarray([10, 10]),
        validation_sample_ids=np.asarray(["va", "vb"]),
    )
    digest = hashlib.sha256(features.read_bytes()).hexdigest()
    metadata_path.write_text(
        json.dumps({
            "status": "PASS_FROZEN_VIDEO_STATE_ACTION_FEATURE_EXTRACTION",
            "feature_file_sha256": "0" * 64 if mismatch_hash else digest,
            "samples_by_task": {"train": {"task": 3}, "validation": {"task": 2}},
        }),
        encoding="utf-8",
    )
    return features, metadata_path


def test_action_label_audit_counts_repeats_constant_dimensions_and_query_dependence(tmp_path):
    features, metadata = _write_cache(tmp_path)

    result = audit_action_labels(features, metadata)

    task = result["splits"]["train"]["tasks"]["task"]
    assert task["unique_action_vectors_rounded_1e-5"] == 2
    assert task["duplicate_action_fraction_rounded_1e-5"] == pytest.approx(1 / 3)
    assert task["constant_action_dimensions"] == [1]
    assert task["adjacent_query_pairs"] == 1
    assert task["adjacent_query_action_cosine_median"] == pytest.approx(1.0)
    assert result["splits"]["validation"]["unique_episodes"] == 2


def test_action_label_audit_fails_closed_on_cache_hash_mismatch(tmp_path):
    features, metadata = _write_cache(tmp_path, mismatch_hash=True)

    with pytest.raises(ValueError, match="SHA-256"):
        audit_action_labels(features, metadata)
