"""NumPy-only crowd-vote target and score helpers for VizWiz audits."""

from __future__ import annotations

import numpy as np


def _validate_votes(crowd_unanswerable_votes: np.ndarray) -> np.ndarray:
    votes = np.asarray(crowd_unanswerable_votes)
    if (
        votes.ndim != 1
        or not np.issubdtype(votes.dtype, np.integer)
        or not np.isin(votes, np.arange(11)).all()
    ):
        raise ValueError("crowd vote counts must be a 1-D integer array in [0, 10]")
    return votes


def soft_vote_targets(crowd_unanswerable_votes: np.ndarray) -> np.ndarray:
    """Return [unanswerable, answerable] crowd-vote proportions for each row."""
    votes = _validate_votes(crowd_unanswerable_votes)
    unanswerable = votes.astype(np.float32) / 10.0
    return np.column_stack((unanswerable, 1.0 - unanswerable))


def crowd_vote_metrics(probabilities: np.ndarray, crowd_votes: np.ndarray) -> dict[str, float]:
    """Score predicted answerability probability against fractional vote outcomes."""
    probs = np.asarray(probabilities, dtype=np.float64)
    votes = _validate_votes(crowd_votes)
    if (
        probs.ndim != 2
        or probs.shape[1] != 2
        or votes.shape != (len(probs),)
        or not np.isfinite(probs).all()
        or np.any(probs < 0)
        or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    ):
        raise ValueError("invalid probabilities or crowd vote counts")
    target = 1.0 - votes.astype(np.float64) / 10.0
    predicted = probs[:, 1]
    cross_entropy = -(
        target * np.log(np.clip(predicted, 1e-12, 1.0))
        + (1.0 - target) * np.log(np.clip(1.0 - predicted, 1e-12, 1.0))
    )
    ece = 0.0
    for lower in np.linspace(0.0, 1.0, 16)[:-1]:
        upper = lower + 1.0 / 15
        selected = (predicted > lower) & (predicted <= upper)
        if selected.any():
            ece += selected.mean() * abs(predicted[selected].mean() - target[selected].mean())
    return {
        "crowd_vote_cross_entropy": float(cross_entropy.mean()),
        "crowd_vote_brier": float(np.square(predicted - target).mean()),
        "crowd_vote_ece_15": float(ece),
        "mean_crowd_answerable_vote_fraction": float(target.mean()),
    }
