"""Dependency-light metrics for the RoboCasa target-human evaluation."""

from __future__ import annotations

import numpy as np


def regression_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    train_mean: np.ndarray,
    train_std: np.ndarray,
) -> dict:
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    train_mean = np.asarray(train_mean, dtype=np.float64)
    train_std = np.asarray(train_std, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError("truth and prediction must share a [samples, dimensions] shape")
    if train_mean.shape != (truth.shape[1],) or train_std.shape != train_mean.shape:
        raise ValueError("train-only normalization shape differs from the targets")
    if not all(np.isfinite(values).all() for values in (truth, prediction, train_mean, train_std)):
        raise ValueError("metrics received non-finite values")
    error = prediction - truth
    normalized_error = error / np.maximum(train_std, 1e-6)
    return {
        "count": int(truth.shape[0]),
        "dimensions": int(truth.shape[1]),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "normalized_mae": float(np.abs(normalized_error).mean()),
        "mae_by_dimension": np.abs(error).mean(axis=0).tolist(),
        "rmse_by_dimension": np.sqrt(np.square(error).mean(axis=0)).tolist(),
        "normalized_mae_by_dimension": np.abs(normalized_error).mean(axis=0).tolist(),
    }


def paired_scene_bootstrap(
    full_by_scene: dict[str, float],
    control_by_scene: dict[str, float],
    *,
    replicates: int = 10_000,
    seed: int = 17,
) -> dict:
    if not full_by_scene or set(full_by_scene) != set(control_by_scene):
        raise ValueError("paired scene bootstrap requires matching non-empty scene keys")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    scenes = sorted(full_by_scene)
    full = np.asarray([full_by_scene[name] for name in scenes], dtype=np.float64)
    control = np.asarray([control_by_scene[name] for name in scenes], dtype=np.float64)
    if not np.isfinite(full).all() or not np.isfinite(control).all():
        raise ValueError("scene bootstrap received non-finite values")
    differences = control - full
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(scenes), size=(replicates, len(scenes)))
    samples = differences[indices].mean(axis=1)
    return {
        "scene_group_count": len(scenes),
        "replicates": replicates,
        "seed": seed,
        "contrast": "control_mae_minus_full_mae; positive favors full inputs",
        "mean_scene_difference": float(differences.mean()),
        "percentile_95_interval": [
            float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)),
        ],
        "scene_differences": {
            name: float(value) for name, value in zip(scenes, differences, strict=True)
        },
        "interpretation": "descriptive; only ten independent scene groups",
    }


def aggregate_scene_and_episode_metrics(
    records: list[dict], prediction: dict[str, np.ndarray], stats: dict[str, np.ndarray]
) -> tuple[list[dict], list[dict]]:
    groups: dict[str, list[int]] = {}
    episodes: dict[tuple[str, int], list[int]] = {}
    for index, row in enumerate(records):
        groups.setdefault(row["scene_group"], []).append(index)
        episodes.setdefault((row["scene_group"], int(row["episode_index"])), []).append(index)

    def summarize(indices: list[int], identity: dict) -> dict:
        ids = np.asarray(indices, dtype=np.int64)
        action = regression_metrics(
            prediction["action_target"][ids],
            prediction["action_prediction"][ids],
            stats["action_mean"],
            stats["action_std"],
        )
        result = {**identity, "sample_count": len(ids), "action": action}
        if "future_state_target" in prediction:
            result["future_state"] = regression_metrics(
                prediction["future_state_target"][ids],
                prediction["future_state_prediction"][ids],
                stats["future_mean"],
                stats["future_std"],
            )
        return result

    by_scene = [
        summarize(indices, {"scene_group": scene}) for scene, indices in sorted(groups.items())
    ]
    by_episode = [
        summarize(indices, {"scene_group": scene, "episode_index": episode})
        for (scene, episode), indices in sorted(episodes.items())
    ]
    return by_scene, by_episode
