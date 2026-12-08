import numpy as np
import pytest

from scripts.pretrained_reuse.audit_robocasa365_future_gripper_baselines import (
    fit_logistic,
    metrics,
    predict_logistic,
    query_positions,
    split_groups,
    validate_train_receipt,
)


@pytest.mark.parametrize(
    ("length", "expected"),
    [(1, []), (20, []), (21, [0]), (41, [0, 20]), (42, [0, 20])],
)
def test_query_positions_uses_complete_non_overlapping_future_windows(length, expected):
    assert query_positions(length).tolist() == expected


def test_group_split_is_deterministic_disjoint_and_complete():
    groups = [f"group-{index}" for index in range(50)]
    train_a, holdout_a = split_groups(groups)
    train_b, holdout_b = split_groups(list(reversed(groups)))
    assert train_a == train_b
    assert holdout_a == holdout_b
    assert train_a.isdisjoint(holdout_a)
    assert train_a | holdout_a == set(groups)


def test_group_split_rejects_too_few_groups():
    with pytest.raises(ValueError, match="five unique groups"):
        split_groups(["a", "b", "a", "c", "d"])


def test_train_receipt_must_explicitly_exclude_validation_and_reserved_labels():
    receipt = {
        "source": {"revision": "522e4ffa3bb9d9729f79b241c65fc9e589f2659c"},
        "frozen_split": {
            "validation_labels_or_parquet_read": False,
            "prior_or_reserved_episode_labels_read": False,
        },
        "episode_receipts": [{"partition": "atomic"}],
    }
    validate_train_receipt(receipt)
    receipt["frozen_split"]["validation_labels_or_parquet_read"] = True
    with pytest.raises(ValueError, match="not TRAIN-only"):
        validate_train_receipt(receipt)


def test_train_receipt_rejects_missing_split_attestation():
    receipt = {
        "source": {"revision": "522e4ffa3bb9d9729f79b241c65fc9e589f2659c"},
        "episode_receipts": [{"partition": "atomic"}],
    }
    with pytest.raises(ValueError, match="not TRAIN-only"):
        validate_train_receipt(receipt)


def test_logistic_readout_is_deterministic_and_returns_finite_probabilities():
    features = np.asarray([[-2.0], [-1.0], [1.0], [2.0]], dtype=np.float32)
    labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
    first = fit_logistic(features, labels, updates=100, batch_size=4)
    second = fit_logistic(features, labels, updates=100, batch_size=4)
    assert np.array_equal(predict_logistic(features, first), predict_logistic(features, second))
    probability = predict_logistic(features, first)
    assert np.isfinite(probability).all()
    assert probability[0] < probability[-1]


def test_metrics_handles_single_class_subset_with_finite_values():
    result = metrics(np.asarray([1, 1]), np.asarray([0.8, 0.7]))
    assert result["n"] == 2
    assert result["accuracy"] == 1.0
    assert np.isfinite(result["nll"])
    assert np.isfinite(result["brier_binary"])
