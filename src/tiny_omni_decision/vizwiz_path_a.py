"""Small trainable readout over frozen VizWiz image and question features."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


class VizWizFusionReadout(nn.Module):
    """Compare question-only, image-only and cross-attended paired evidence."""

    def __init__(self, hidden_size: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.question_projection = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, hidden_size), nn.GELU()
        )
        self.image_projection = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, hidden_size), nn.GELU()
        )
        self.question_to_image = nn.MultiheadAttention(
            hidden_size, num_heads=8, batch_first=True
        )
        self.gate = nn.Linear(hidden_size * 3, 2)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 3),
            nn.Linear(hidden_size * 3, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def forward(
        self,
        question_features: Tensor,
        image_tokens: Tensor,
        *,
        mode: str = "paired",
    ) -> tuple[Tensor, Tensor]:
        if mode not in {"text_only", "image_only", "paired"}:
            raise ValueError(f"unknown evidence mode: {mode}")
        if question_features.ndim != 2 or question_features.shape[1] != 384:
            raise ValueError("question features must have shape [batch,384]")
        if image_tokens.ndim != 3 or image_tokens.shape[1:] != (17, 384):
            raise ValueError("image tokens must have shape [batch,17,384]")
        if question_features.shape[0] != image_tokens.shape[0]:
            raise ValueError("question and image batch sizes differ")

        batch_size = question_features.shape[0]
        zeros = question_features.new_zeros(batch_size, self.question_projection[1].out_features)
        if mode == "text_only":
            question = self.question_projection(question_features)
            image = zeros
            cross = zeros
            gate = question_features.new_zeros(batch_size, 2)
            gate[:, 0] = 1
        elif mode == "image_only":
            question = zeros
            projected_tokens = self.image_projection(image_tokens)
            image = (projected_tokens[:, 0] + projected_tokens[:, 1:].mean(dim=1)) / 2
            cross = zeros
            gate = question_features.new_zeros(batch_size, 2)
            gate[:, 1] = 1
        else:
            question = self.question_projection(question_features)
            projected_tokens = self.image_projection(image_tokens)
            image = (projected_tokens[:, 0] + projected_tokens[:, 1:].mean(dim=1)) / 2
            cross, _ = self.question_to_image(
                question.unsqueeze(1), projected_tokens, projected_tokens, need_weights=False
            )
            cross = cross.squeeze(1)
            gate = torch.softmax(self.gate(torch.cat([question, image, cross], dim=-1)), dim=-1)

        fused = gate[:, :1] * question + gate[:, 1:] * image
        interaction = question * image
        logits = self.classifier(torch.cat([fused, cross, interaction], dim=-1))
        return logits, gate


def classification_metrics(
    probabilities: np.ndarray, targets: np.ndarray
) -> dict[str, float | None]:
    probs = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.int64)
    if (
        probs.ndim != 2
        or probs.shape[1] != 2
        or truth.shape != (len(probs),)
        or len(truth) == 0
        or not np.isfinite(probs).all()
        or np.any(probs < 0)
        or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        or not np.isin(truth, [0, 1]).all()
    ):
        raise ValueError("invalid binary probability or target arrays")
    prediction = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = prediction == truth
    ece = 0.0
    for lower in np.linspace(0.0, 1.0, 16)[:-1]:
        upper = lower + 1.0 / 15
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    one_hot = np.eye(2, dtype=np.float64)[truth]
    return {
        "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.clip(probs[np.arange(len(truth)), truth], 1e-12, 1.0)).mean()),
        "brier": float(np.square(probs - one_hot).sum(axis=1).mean()),
        "ece_15": float(ece),
        "mean_confidence": float(confidence.mean()),
        "answerable_accuracy": float((prediction[truth == 1] == 1).mean())
        if np.any(truth == 1)
        else None,
        "unanswerable_accuracy": float((prediction[truth == 0] == 0).mean())
        if np.any(truth == 0)
        else None,
    }


def group_macro_metrics(
    probabilities: np.ndarray, targets: np.ndarray, groups: np.ndarray
) -> dict[str, float | int]:
    """Report Accuracy/NLL with equal contribution from each normalized-question group."""
    probs = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.int64)
    group_ids = np.asarray(groups)
    if group_ids.shape != truth.shape:
        raise ValueError("question group IDs and targets have different shapes")
    classification_metrics(probs, truth)
    unique = np.unique(group_ids)
    group_accuracies = []
    group_nlls = []
    for group in unique:
        selected = group_ids == group
        group_probabilities = probs[selected]
        group_targets = truth[selected]
        predictions = group_probabilities.argmax(axis=1)
        group_accuracies.append(float((predictions == group_targets).mean()))
        group_nlls.append(
            float(
                -np.log(
                    np.clip(
                        group_probabilities[np.arange(len(group_targets)), group_targets],
                        1e-12,
                        1.0,
                    )
                ).mean()
            )
        )
    return {
        "rows": int(len(truth)),
        "question_groups": int(len(unique)),
        "macro_group_accuracy": float(np.mean(group_accuracies)),
        "macro_group_nll": float(np.mean(group_nlls)),
        "groups_accuracy_at_or_below_50pct": int(np.sum(np.asarray(group_accuracies) <= 0.5)),
    }


def image_derangement(image_indices: np.ndarray, seed: int = 17017) -> np.ndarray:
    """Return a deterministic row permutation that changes every exact image."""
    values = np.asarray(image_indices)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("image derangement needs at least two rows")
    unique, counts = np.unique(values, return_counts=True)
    largest_group = int(counts.max())
    if largest_group * 2 > len(values):
        raise ValueError("no full image derangement exists for these repeated assets")
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(values == key)) for key in unique]
    group_order = rng.permutation(len(groups))
    order = np.concatenate([groups[index] for index in group_order])
    donors = np.roll(order, -largest_group)
    if not np.all(values[donors] != values[order]):
        raise AssertionError("constructed image derangement retained an exact image")
    permutation = np.empty(len(values), dtype=np.int64)
    permutation[order] = donors
    return permutation


def equal_group_sample_weights(groups: np.ndarray) -> np.ndarray:
    """Set sample weights so each normalized-question group has equal total mass."""
    values = np.asarray(groups)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("group weights need a nonempty one-dimensional group array")
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    weights = len(values) / (len(counts) * counts[inverse])
    if not np.isfinite(weights).all() or not np.isclose(weights.sum(), len(values)):
        raise AssertionError("group weights do not preserve the total sample weight")
    return weights.astype(np.float32)


def grouped_bootstrap_delta(
    first: np.ndarray,
    second: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int = 17,
    repetitions: int = 1000,
) -> dict[str, object]:
    """Paired percentile CI for first-minus-second Accuracy and NLL by group."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    group_ids = np.asarray(groups)
    if a.shape != b.shape or a.shape != (len(y), 2) or group_ids.shape != y.shape:
        raise ValueError("bootstrap arrays have inconsistent shapes")
    unique = np.unique(group_ids)
    if len(unique) < 2 or repetitions < 1:
        raise ValueError("bootstrap needs multiple groups and positive repetitions")
    group_rows = [np.flatnonzero(group_ids == key) for key in unique]
    rng = np.random.default_rng(seed)
    acc_deltas = np.empty(repetitions, dtype=np.float64)
    nll_deltas = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        chosen = rng.integers(0, len(group_rows), size=len(group_rows))
        row_indices = np.concatenate([group_rows[item] for item in chosen])
        target = y[row_indices]
        pred_a = a[row_indices].argmax(axis=1)
        pred_b = b[row_indices].argmax(axis=1)
        acc_deltas[index] = (pred_a == target).mean() - (pred_b == target).mean()
        selected = np.arange(len(target))
        nll_a = -np.log(np.clip(a[row_indices][selected, target], 1e-12, 1.0)).mean()
        nll_b = -np.log(np.clip(b[row_indices][selected, target], 1e-12, 1.0)).mean()
        nll_deltas[index] = nll_a - nll_b
    return {
        "group_count": int(len(unique)),
        "repetitions": repetitions,
        "seed": seed,
        "accuracy_delta_mean": float(acc_deltas.mean()),
        "accuracy_delta_ci95": [float(x) for x in np.quantile(acc_deltas, [0.025, 0.975])],
        "nll_delta_mean": float(nll_deltas.mean()),
        "nll_delta_ci95": [float(x) for x in np.quantile(nll_deltas, [0.025, 0.975])],
    }
