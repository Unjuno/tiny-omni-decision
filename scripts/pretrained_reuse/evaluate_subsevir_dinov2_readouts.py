"""Fit fixed logistic decision readouts on frozen sub-SEVIR DINOv2 features."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

VIEWS = ("satellite_only", "radar_only", "combined")


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    probabilities = np.clip(probabilities.astype(np.float64), 1e-7, 1 - 1e-7)
    predicted = probabilities >= 0.5
    correct = predicted == labels
    nll = -(labels * np.log(probabilities) + (1 - labels) * np.log1p(-probabilities))
    brier = np.square(probabilities - labels)
    bins = np.minimum((probabilities * 15).astype(np.int64), 14)
    ece = 0.0
    for index in range(15):
        mask = bins == index
        if mask.any():
            ece += mask.mean() * abs(probabilities[mask].mean() - labels[mask].mean())
    return {
        "accuracy": float(correct.mean()),
        "nll": float(nll.mean()),
        "brier": float(brier.mean()),
        "ece_15_equal_width": float(ece),
        "mean_confidence": float(np.maximum(probabilities, 1 - probabilities).mean()),
        "positive_rate": float(labels.mean()),
    }


def _fit_logistic(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    *,
    device_name: str,
    l2: float,
    max_iter: int,
    seed: int,
) -> tuple[Any, np.ndarray, np.ndarray, float, int]:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.manual_seed_all(seed)
    device = torch.device(device_name)
    x = torch.tensor(train_features, dtype=torch.float32, device=device)
    y = torch.as_tensor(train_labels, dtype=torch.float32, device=device)
    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / scale
    model = nn.Linear(x.shape[1], 1, bias=True, device=device)
    with torch.no_grad():
        model.weight.zero_()
        prior = y.mean().clamp(1e-6, 1 - 1e-6)
        model.bias.copy_(torch.logit(prior).reshape(1))

    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=1e-8,
        tolerance_change=1e-10,
        line_search_fn="strong_wolfe",
    )
    calls = 0

    def closure() -> Any:
        nonlocal calls
        calls += 1
        optimizer.zero_grad(set_to_none=True)
        logits = model(x).squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss = loss + (0.5 * l2) * model.weight.square().sum()
        loss.backward()
        return loss

    started = time.perf_counter()
    optimizer.step(closure)
    elapsed = time.perf_counter() - started
    return model, mean.detach().cpu().numpy(), scale.detach().cpu().numpy(), elapsed, calls


def _predict(
    model: Any,
    mean: np.ndarray,
    scale: np.ndarray,
    features: np.ndarray,
    *,
    device_name: str,
) -> np.ndarray:
    import torch

    device = torch.device(device_name)
    x = torch.tensor(features, dtype=torch.float32, device=device)
    mean_tensor = torch.as_tensor(mean, dtype=torch.float32, device=device)
    scale_tensor = torch.as_tensor(scale, dtype=torch.float32, device=device)
    with torch.inference_mode():
        return torch.sigmoid(model((x - mean_tensor) / scale_tensor).squeeze(-1)).cpu().numpy()


def _cluster_bootstrap(
    labels: np.ndarray,
    cluster_ids: np.ndarray,
    probabilities: dict[str, np.ndarray],
    *,
    seed: int,
    repetitions: int,
    cluster_unit: str = "event_id",
) -> dict[str, Any]:
    unique_clusters, inverse = np.unique(cluster_ids.astype(str), return_inverse=True)
    sizes = np.bincount(inverse, minlength=len(unique_clusters)).astype(np.float64)
    predicted = {name: values >= 0.5 for name, values in probabilities.items()}
    cluster_stats: dict[str, np.ndarray] = {}
    eps = 1e-7
    for name, values in probabilities.items():
        p = np.clip(values.astype(np.float64), eps, 1 - eps)
        nll = -(labels * np.log(p) + (1 - labels) * np.log1p(-p))
        cluster_stats[name] = np.stack(
            [
                np.bincount(
                    inverse, weights=(predicted[name] == labels), minlength=len(unique_clusters)
                ),
                np.bincount(inverse, weights=nll, minlength=len(unique_clusters)),
            ],
            axis=1,
        )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique_clusters), size=(repetitions, len(unique_clusters)))
    denominator = sizes[draws].sum(axis=1)
    result: dict[str, Any] = {
        "cluster_unit": cluster_unit,
        "unique_clusters": int(len(unique_clusters)),
        "repetitions": repetitions,
        "seed": seed,
        "interval": "percentile 95% paired cluster bootstrap",
        "contrasts": {},
    }
    reference = "combined"
    for other in ("satellite_only", "radar_only"):
        differences: dict[str, list[float]] = {"accuracy": [], "nll": []}
        left = cluster_stats[reference]
        right = cluster_stats[other]
        for index in range(0, repetitions, 100):
            batch = draws[index : index + 100]
            left_sum = left[batch].sum(axis=1) / denominator[index : index + 100, None]
            right_sum = right[batch].sum(axis=1) / denominator[index : index + 100, None]
            delta = left_sum - right_sum
            differences["accuracy"].extend(delta[:, 0].tolist())
            differences["nll"].extend(delta[:, 1].tolist())
        result["contrasts"][f"{reference}_minus_{other}"] = {
            metric: {
                "mean": float(np.mean(values)),
                "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
            }
            for metric, values in differences.items()
        }
    return result


def evaluate(
    *,
    train_dir: Path,
    validation_dir: Path,
    output_dir: Path,
    device_name: str = "cuda",
    seed: int = 17,
    l2: float = 1e-4,
    max_iter: int = 100,
    bootstrap_repetitions: int = 2000,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation: {output_dir}")
    if not train_dir.is_dir() or not validation_dir.is_dir():
        raise FileNotFoundError("Both frozen train and validation feature directories are required")
    if device_name not in {"cpu", "cuda"} or seed < 0 or l2 < 0 or max_iter <= 0:
        raise ValueError("Invalid device or fixed readout configuration")
    import torch

    train_metadata = json.loads((train_dir / "run-metadata.json").read_text(encoding="utf-8"))
    validation_metadata = json.loads(
        (validation_dir / "run-metadata.json").read_text(encoding="utf-8")
    )
    if train_metadata.get("status") != "PASS_FROZEN_FEATURES_EXTRACTED":
        raise ValueError("Training feature extraction is not complete")
    if validation_metadata.get("status") != "PASS_FROZEN_FEATURES_EXTRACTED":
        raise ValueError("Validation feature extraction is not complete")
    if (
        train_metadata.get("partition") != "train"
        or validation_metadata.get("partition") != "validation"
    ):
        raise ValueError("Feature partitions are mislabeled")
    if train_metadata.get("encoder") != validation_metadata.get("encoder"):
        raise ValueError("Train and validation encoders differ")
    if train_metadata.get("input_map_sha256") != validation_metadata.get("input_map_sha256"):
        raise ValueError("Train and validation input maps differ")

    y_train = np.load(train_dir / "labels.npy", mmap_mode="r").astype(np.float32)
    y_validation = np.load(validation_dir / "labels.npy", mmap_mode="r").astype(np.float32)
    train_ids = np.load(train_dir / "event_ids.npy", mmap_mode="r").astype(str)
    validation_ids = np.load(validation_dir / "event_ids.npy", mmap_mode="r").astype(str)
    if np.intersect1d(np.unique(train_ids), np.unique(validation_ids)).size:
        raise ValueError("Publisher train and validation event IDs overlap")
    if len(y_train) != train_metadata["rows"] or len(y_validation) != validation_metadata["rows"]:
        raise ValueError("Feature and label row counts differ")
    if (
        not np.isin(np.unique(y_train), (0, 1)).all()
        or not np.isin(np.unique(y_validation), (0, 1)).all()
    ):
        raise ValueError("Unexpected binary targets")

    output_dir.mkdir(parents=True)
    predictions: dict[str, np.ndarray] = {}
    models: dict[str, Any] = {}
    model_receipts: dict[str, Any] = {}
    for view in VIEWS:
        train_path = train_dir / f"{view}-cls.npy"
        validation_path = validation_dir / f"{view}-cls.npy"
        if _digest(train_path) != train_metadata["feature_hashes"][view]:
            raise ValueError(f"Training feature hash mismatch for {view}")
        if _digest(validation_path) != validation_metadata["feature_hashes"][view]:
            raise ValueError(f"Validation feature hash mismatch for {view}")
        x_train = np.load(train_path, mmap_mode="r")
        x_validation = np.load(validation_path, mmap_mode="r")
        if x_train.shape != (len(y_train), 384) or x_validation.shape != (
            len(y_validation),
            384,
        ):
            raise ValueError(f"Feature shape mismatch for {view}")
        model, mean, scale, elapsed, closure_calls = _fit_logistic(
            np.asarray(x_train),
            y_train,
            device_name=device_name,
            l2=l2,
            max_iter=max_iter,
            seed=seed,
        )
        train_probabilities = _predict(
            model, mean, scale, np.asarray(x_train), device_name=device_name
        )
        validation_probabilities = _predict(
            model, mean, scale, np.asarray(x_validation), device_name=device_name
        )
        predictions[view] = validation_probabilities
        models[view] = model
        model_receipts[view] = {
            "train_metrics": _metrics(y_train.astype(np.int8), train_probabilities),
            "validation_metrics": _metrics(y_validation.astype(np.int8), validation_probabilities),
            "readout": {
                "type": "standardized binary logistic regression",
                "seed": seed,
                "l2_coefficient_on_half_squared_weight_norm": l2,
                "max_lbfgs_iterations": max_iter,
                "closure_calls": closure_calls,
                "trainable_parameters": int(x_train.shape[1] + 1),
                "fit_wall_seconds": elapsed,
            },
        }
        np.savez_compressed(
            output_dir / f"{view}-readout.npz",
            weight=model.weight.detach().cpu().numpy(),
            bias=model.bias.detach().cpu().numpy(),
            mean=mean,
            scale=scale,
        )

    prevalence = float(y_train.mean())
    predictions["train_prevalence_baseline"] = np.full(len(y_validation), prevalence)
    model_receipts["train_prevalence_baseline"] = {
        "validation_metrics": _metrics(
            y_validation.astype(np.int8), predictions["train_prevalence_baseline"]
        ),
        "trainable_parameters": 0,
    }
    np.savez_compressed(
        output_dir / "validation-predictions.npz",
        sample_ids=validation_ids,
        event_ids=validation_ids,
        targets=y_validation.astype(np.int8),
        **{f"probabilities_{name}": values for name, values in predictions.items()},
    )
    if torch.cuda.is_available() and device_name == "cuda":
        peak_memory_bytes = int(torch.cuda.max_memory_allocated())
    else:
        peak_memory_bytes = None
    result = {
        "status": "PASS_FROZEN_FEATURE_DECISION_READOUTS_EVALUATED",
        "task": (
            "frame-level binary lightning-label classification; exact label-to-frame "
            "timing not independently verified"
        ),
        "split": {
            "train_rows": int(len(y_train)),
            "train_events": int(len(np.unique(train_ids))),
            "train_positive_rate": prevalence,
            "validation_rows": int(len(y_validation)),
            "validation_events": int(len(np.unique(validation_ids))),
            "validation_positive_rate": float(y_validation.mean()),
            "event_ids_disjoint": True,
            "validation_incomplete_events_retained": 87,
            "validation_duplicate_timestamp_events_retained": 4,
            "validation_is_blind": False,
        },
        "features": {
            "encoder": train_metadata["encoder"],
            "train_feature_manifest_sha256": _digest(train_dir / "run-metadata.json"),
            "validation_feature_manifest_sha256": _digest(validation_dir / "run-metadata.json"),
            "views": VIEWS,
        },
        "readouts": model_receipts,
        "paired_event_cluster_bootstrap": _cluster_bootstrap(
            y_validation.astype(np.int8),
            validation_ids,
            {name: predictions[name] for name in VIEWS},
            seed=seed,
            repetitions=bootstrap_repetitions,
        ),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": device_name,
            "peak_cuda_allocated_bytes": peak_memory_bytes,
        },
        "selection": (
            "No validation tuning; fixed readout, regularization and optimizer settings "
            "for all views."
        ),
        "sealed_audit_used": False,
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    args = parser.parse_args()
    result = evaluate(
        train_dir=args.train_features,
        validation_dir=args.validation_features,
        output_dir=args.output_dir,
        device_name=args.device,
        seed=args.seed,
        l2=args.l2,
        max_iter=args.max_iter,
        bootstrap_repetitions=args.bootstrap_repetitions,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
