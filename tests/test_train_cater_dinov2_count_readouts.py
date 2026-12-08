import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.pretrained_reuse import train_cater_dinov2_count_readouts as training  # noqa: E402
from scripts.pretrained_reuse.train_cater_dinov2_count_readouts import (  # noqa: E402
    FEATURE_DIM,
    INPUT_STEPS,
    CountReadout,
    _shared_gradient_cosine,
    metrics,
    paired_video_bootstrap,
    split_observed_and_future,
)


def test_future_readout_has_decision_and_separate_latent_prediction_outputs() -> None:
    model = CountReadout("lstm_future")
    sequence = torch.randn(3, INPUT_STEPS, FEATURE_DIM)

    logits, future_feature = model(sequence)

    assert logits.shape == (3, 11)
    assert future_feature is not None
    assert future_feature.shape == (3, FEATURE_DIM)


def test_frame_24_is_auxiliary_target_and_never_enters_decision_sequence() -> None:
    features = torch.arange(8, dtype=torch.float32).view(1, 8, 1).expand(-1, -1, FEATURE_DIM)

    observed, future = split_observed_and_future(features)

    assert observed.shape == (1, 7, FEATURE_DIM)
    assert torch.all(observed[:, -1] == 6)
    assert torch.all(future == 7)


def test_readout_metrics_keep_fixed_option_space_and_report_per_class_support() -> None:
    logits = torch.tensor(
        [
            [0.0, 0, 0, 0, 3.0, 0, 0, 0, 0, 0, 0],
            [0.0, 0, 0, 0, 0, 2.0, 0, 0, 0, 0, 0],
            [0.0, 0, 0, 0, 0, 0, 0, 1.0, 0, 0, 0],
        ]
    )
    labels = torch.tensor([4, 5, 7])

    result = metrics(logits, labels)

    assert result["examples"] == 3
    assert result["accuracy"] == 1.0
    assert result["class_metrics"]["4"]["support"] == 1
    assert result["class_metrics"]["10"] == {"support": 0, "accuracy": None}


def test_shared_gradient_cosine_detects_orthogonal_task_pressure() -> None:
    shared = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    primary = shared[0]
    auxiliary = shared[1]

    cosine = _shared_gradient_cosine(primary, auxiliary, (shared,))

    assert abs(cosine) < 1e-6


def test_tiny_cpu_fit_keeps_best_and_final_weights_and_gradient_diagnostics(
    monkeypatch,
) -> None:
    monkeypatch.setattr(training, "MAX_EPOCHS", 2)
    monkeypatch.setattr(training, "PATIENCE", 2)
    monkeypatch.setattr(training, "BATCH_SIZE", 4)
    train_x = torch.randn(8, 8, FEATURE_DIM)
    train_y = torch.tensor([4, 5, 6, 7, 4, 5, 6, 7])
    validation_x = torch.randn(4, 8, FEATURE_DIM)
    validation_y = torch.tensor([4, 5, 6, 7])

    result, logits, best_state, final_state = training.fit_mode(
        "lstm_future",
        train_x,
        train_y,
        validation_x,
        validation_y,
        torch.device("cpu"),
    )

    assert logits.shape == (4, 11)
    assert result["epochs_completed"] == 2
    assert result["shared_gradient_cosine_primary_vs_future_first_8_batches"]
    assert set(best_state) == set(final_state)


def test_paired_video_bootstrap_is_deterministic_for_identical_id_pairs() -> None:
    labels = np.array([4, 5, 6])
    probabilities_a = np.full((3, 11), 0.001, dtype=np.float64)
    probabilities_b = np.full((3, 11), 0.001, dtype=np.float64)
    probabilities_a[np.arange(3), labels] = 0.99
    probabilities_b[:, 0] = 0.99
    probabilities_a /= probabilities_a.sum(axis=1, keepdims=True)
    probabilities_b /= probabilities_b.sum(axis=1, keepdims=True)

    first = paired_video_bootstrap(
        labels, probabilities_a, probabilities_b, replicates=100, seed=9
    )
    second = paired_video_bootstrap(
        labels, probabilities_a, probabilities_b, replicates=100, seed=9
    )

    assert first == second
    assert first["accuracy_difference_a_minus_b"]["point"] == 1.0
