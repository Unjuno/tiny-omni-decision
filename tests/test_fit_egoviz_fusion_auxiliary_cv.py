from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch", reason="optional frozen-feature model dependency")

import torch

from scripts.fit_egoviz_fusion_auxiliary_cv import (
    FusionReadout,
    _metrics,
    _read_selected_npy_rows,
    _stratified_group_splits,
)


def test_fusion_readouts_return_option_logits_and_optional_future_prediction() -> None:
    video = torch.randn(2, 8, 768)
    candidates = torch.randn(2, 4, 6, 16, 512)

    for cross_attention, auxiliary in ((False, False), (True, False), (True, True)):
        model = FusionReadout(
            cross_attention=cross_attention,
            auxiliary_prediction=auxiliary,
        )
        logits, future = model(video, candidates)
        assert logits.shape == (2, 4)
        assert torch.isfinite(logits).all()
        if auxiliary:
            assert future is not None and future.shape == (2, 6 * 128)
            assert torch.isfinite(future).all()
        else:
            assert future is None


def test_metrics_are_multiclass_and_well_formed() -> None:
    metrics = _metrics(
        np.asarray([0, 1]),
        np.asarray([[4.0, 0.0, -1.0, -2.0], [0.0, 3.0, -1.0, -2.0]]),
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["nll"] < 0.1
    assert metrics["brier"] < 0.1
    assert 0 <= metrics["ece_15_bins"] <= 1


def test_npz_extractor_materializes_only_selected_feature_rows(tmp_path) -> None:
    values = np.arange(5 * 2 * 3, dtype=np.float32).reshape(5, 2, 3)
    archive = tmp_path / "features.npz"
    np.savez_compressed(archive, features=values)

    selected = _read_selected_npy_rows(archive, "features", {1, 4})

    assert set(selected) == {1, 4}
    np.testing.assert_array_equal(selected[1], values[1])
    np.testing.assert_array_equal(selected[4], values[4])


def test_stratified_folds_keep_each_group_wholly_in_validation_once() -> None:
    groups = np.repeat(np.asarray([f"g{index}" for index in range(8)]), 4)
    labels = np.tile(np.asarray([0, 1, 2, 3]), 8)

    splits = _stratified_group_splits(labels, groups, n_splits=4, seed=17)

    validation_rows = []
    for training, validation in splits:
        assert not set(groups[training]) & set(groups[validation])
        validation_rows.extend(validation.tolist())
    assert sorted(validation_rows) == list(range(len(groups)))
