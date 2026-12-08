"""Train small frozen-feature readouts for a CATER frame-24 Decision task."""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OPTIONS = tuple(range(11))
INPUT_STEPS = 7
FEATURE_DIM = 384
HIDDEN_DIM = 128
SEED = 17
MAX_EPOCHS = 200
PATIENCE = 20
MIN_DELTA = 1e-5
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 17_001


class CountReadout(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
        if mode in {"last", "mean"}:
            self.classifier = nn.Linear(FEATURE_DIM, len(OPTIONS))
        elif mode in {"lstm", "lstm_future"}:
            self.temporal = nn.LSTM(FEATURE_DIM, HIDDEN_DIM, batch_first=True)
            self.classifier = nn.Linear(HIDDEN_DIM, len(OPTIONS))
            if mode == "lstm_future":
                self.future_projection = nn.Linear(HIDDEN_DIM, FEATURE_DIM)
        else:
            raise ValueError(f"unknown readout mode: {mode}")

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.mode == "last":
            latent = sequence[:, -1]
        elif self.mode == "mean":
            latent = sequence.mean(dim=1)
        else:
            _, (hidden, _) = self.temporal(sequence)
            latent = hidden[-1]
        logits = self.classifier(latent)
        prediction = (
            self.future_projection(latent) if self.mode == "lstm_future" else None
        )
        return logits, prediction


def split_observed_and_future(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if features.ndim != 3 or features.shape[1:] != (INPUT_STEPS + 1, FEATURE_DIM):
        raise ValueError("expected eight ordered 384-dimensional frame features")
    return features[:, :INPUT_STEPS], features[:, INPUT_STEPS]


def _ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(confidence)
    value = 0.0
    for index in range(bins):
        in_bin = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if in_bin.any():
            value += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(value) if total else float("nan")


def metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    probabilities = logits.softmax(dim=-1)
    predictions = probabilities.argmax(dim=-1)
    targets = F.one_hot(labels, num_classes=len(OPTIONS)).to(probabilities.dtype)
    confidence = probabilities.max(dim=-1).values.cpu().numpy()
    correct = predictions.eq(labels).cpu().numpy()
    support = torch.bincount(labels, minlength=len(OPTIONS)).cpu().tolist()
    class_accuracy = {}
    present_recalls = []
    for option, count in enumerate(support):
        if count:
            recall = float((predictions[labels == option] == option).float().mean().item())
            class_accuracy[str(option)] = {"support": int(count), "accuracy": recall}
            present_recalls.append(recall)
        else:
            class_accuracy[str(option)] = {"support": 0, "accuracy": None}
    return {
        "examples": int(labels.numel()),
        "accuracy": float(correct.mean()) if len(correct) else float("nan"),
        "macro_accuracy_present_classes": (
            float(np.mean(present_recalls)) if present_recalls else float("nan")
        ),
        "nll": float(F.cross_entropy(logits, labels).item()),
        "brier": float(((probabilities - targets) ** 2).sum(dim=-1).mean().item()),
        "ece_15": _ece(confidence, correct),
        "mean_confidence": float(confidence.mean()) if len(confidence) else float("nan"),
        "mae_count": float((predictions - labels).abs().float().mean().item()),
        "class_metrics": class_accuracy,
    }


def paired_video_bootstrap(
    labels: np.ndarray,
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    if len(labels) == 0 or probabilities_a.shape != probabilities_b.shape:
        raise ValueError("paired bootstrap requires non-empty matched predictions")
    if probabilities_a.shape != (len(labels), len(OPTIONS)):
        raise ValueError("probability arrays do not match labels and fixed options")
    targets_a = probabilities_a[np.arange(len(labels)), labels]
    targets_b = probabilities_b[np.arange(len(labels)), labels]
    correct_a = probabilities_a.argmax(axis=1) == labels
    correct_b = probabilities_b.argmax(axis=1) == labels
    nll_a = -np.log(np.clip(targets_a, 1e-12, 1.0))
    nll_b = -np.log(np.clip(targets_b, 1e-12, 1.0))
    rng = np.random.default_rng(seed)
    accuracy_differences = np.empty(replicates, dtype=np.float64)
    nll_differences = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        indexes = rng.integers(0, len(labels), size=len(labels))
        accuracy_differences[replicate] = (
            correct_a[indexes].mean() - correct_b[indexes].mean()
        )
        nll_differences[replicate] = nll_a[indexes].mean() - nll_b[indexes].mean()
    return {
        "unit": "video; one validation example per unique exact video hash",
        "replicates": replicates,
        "seed": seed,
        "accuracy_difference_a_minus_b": {
            "point": float(correct_a.mean() - correct_b.mean()),
            "ci95_percentile": [
                float(value)
                for value in np.quantile(accuracy_differences, [0.025, 0.975])
            ],
        },
        "nll_difference_a_minus_b": {
            "point": float(nll_a.mean() - nll_b.mean()),
            "ci95_percentile": [
                float(value) for value in np.quantile(nll_differences, [0.025, 0.975])
            ],
        },
    }


def _predict(model: nn.Module, features: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(features), BATCH_SIZE):
            sequence, _ = split_observed_and_future(features[start : start + BATCH_SIZE])
            sequence = sequence.to(device)
            logits, _ = model(sequence)
            batches.append(logits.cpu())
    return torch.cat(batches, dim=0)


def _shared_gradient_cosine(
    primary_loss: torch.Tensor,
    auxiliary_loss: torch.Tensor,
    shared_parameters: tuple[nn.Parameter, ...],
) -> float:
    primary = torch.autograd.grad(
        primary_loss, shared_parameters, retain_graph=True, allow_unused=True
    )
    auxiliary = torch.autograd.grad(
        auxiliary_loss, shared_parameters, retain_graph=True, allow_unused=True
    )
    primary_flat = torch.cat([value.reshape(-1) for value in primary if value is not None])
    auxiliary_flat = torch.cat(
        [value.reshape(-1) for value in auxiliary if value is not None]
    )
    return float(F.cosine_similarity(primary_flat, auxiliary_flat, dim=0).item())


def fit_mode(
    mode: str,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    validation_features: torch.Tensor,
    validation_labels: torch.Tensor,
    device: torch.device,
    max_epochs: int | None = None,
    patience_epochs: int | None = None,
) -> tuple[
    dict[str, Any],
    torch.Tensor,
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
]:
    max_epochs = MAX_EPOCHS if max_epochs is None else max_epochs
    patience_epochs = PATIENCE if patience_epochs is None else patience_epochs
    if max_epochs < 1 or patience_epochs < 1:
        raise ValueError("max_epochs and patience_epochs must be positive")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    model = CountReadout(mode).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    order_generator = torch.Generator(device="cpu").manual_seed(SEED)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_nll = float("inf")
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    gradient_cosines: list[float] = []
    stop_reason = "max_epochs_reached"
    started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        order = torch.randperm(len(train_features), generator=order_generator)
        loss_sum = 0.0
        correct_sum = 0
        seen = 0
        future_loss_sum = 0.0
        for batch_number, start in enumerate(range(0, len(order), BATCH_SIZE)):
            indexes = order[start : start + BATCH_SIZE]
            batch_features = train_features[indexes].to(device)
            batch_labels = train_labels[indexes].to(device)
            sequence, future_target = split_observed_and_future(batch_features)
            logits, future_prediction = model(sequence)
            decision_loss = F.cross_entropy(logits, batch_labels)
            loss = decision_loss
            future_loss = torch.zeros((), device=device)
            if mode == "lstm_future":
                # Frame 24's frozen DINOv2 CLS token is a future latent target,
                # while the readout only sees frames 17-23.
                target = F.normalize(future_target, dim=-1)
                future_loss = 1.0 - F.cosine_similarity(
                    F.normalize(future_prediction, dim=-1), target, dim=-1
                ).mean()
                if epoch == 1 and batch_number < 8:
                    gradient_cosines.append(
                        _shared_gradient_cosine(
                            decision_loss,
                            future_loss,
                            tuple(model.temporal.parameters()),
                        )
                    )
                loss = decision_loss + future_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            size = len(indexes)
            loss_sum += float(decision_loss.detach().item()) * size
            future_loss_sum += float(future_loss.detach().item()) * size
            correct_sum += int(logits.detach().argmax(dim=-1).eq(batch_labels).sum().item())
            seen += size

        train_seconds = time.perf_counter() - epoch_started
        validation_started = time.perf_counter()
        validation_logits = _predict(model, validation_features, device)
        validation_seconds = time.perf_counter() - validation_started
        validation_metrics = metrics(validation_logits, validation_labels)
        epoch_result = {
            "epoch": epoch,
            "train_decision_ce": loss_sum / max(seen, 1),
            "train_accuracy": correct_sum / max(seen, 1),
            "train_future_cosine_loss": future_loss_sum / max(seen, 1),
            "train_seconds": train_seconds,
            "validation_seconds": validation_seconds,
            "validation": validation_metrics,
        }
        history.append(epoch_result)
        if validation_metrics["nll"] < best_nll - MIN_DELTA:
            best_nll = validation_metrics["nll"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience_epochs:
            stop_reason = "validation_nll_patience"
            break

    final_state = copy.deepcopy(model.state_dict())
    final_logits = _predict(model, validation_features, device)
    model.load_state_dict(best_state)
    best_logits = _predict(model, validation_features, device)
    result = {
        "mode": mode,
        "seed": SEED,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "stop_reason": stop_reason,
        "final_validation": metrics(final_logits, validation_labels),
        "best_validation": metrics(best_logits, validation_labels),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "shared_gradient_cosine_primary_vs_future_first_8_batches": gradient_cosines,
        "shared_gradient_cosine_primary_vs_future_mean": (
            float(np.mean(gradient_cosines)) if gradient_cosines else None
        ),
        "history": history,
        "fit_seconds": time.perf_counter() - started,
        "best_state_sha256": _state_sha256(best_state),
        "final_state_sha256": _state_sha256(final_state),
    }
    cpu_state = {key: value.detach().cpu().clone() for key, value in best_state.items()}
    final_cpu_state = {key: value.detach().cpu().clone() for key, value in final_state.items()}
    return result, best_logits, cpu_state, final_cpu_state


def _state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for value in state.values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _load_cache(cache_dir: Path) -> tuple[torch.Tensor, ...]:
    train_features = np.load(cache_dir / "train-features.npy", allow_pickle=False)
    train_labels = np.load(cache_dir / "train-labels.npy", allow_pickle=False)
    validation_features = np.load(cache_dir / "validation-features.npy", allow_pickle=False)
    validation_labels = np.load(cache_dir / "validation-labels.npy", allow_pickle=False)
    if train_features.ndim != 3 or train_features.shape[1:] != (8, FEATURE_DIM):
        raise ValueError("unexpected train feature shape")
    if validation_features.ndim != 3 or validation_features.shape[1:] != (8, FEATURE_DIM):
        raise ValueError("unexpected validation feature shape")
    if train_labels.min(initial=0) < 0 or train_labels.max(initial=0) > 10:
        raise ValueError("train labels must be within fixed option set 0..10")
    if validation_labels.min(initial=0) < 0 or validation_labels.max(initial=0) > 10:
        raise ValueError("validation labels must be within fixed option set 0..10")
    train_features_tensor = torch.from_numpy(train_features.astype(np.float32))
    validation_features_tensor = torch.from_numpy(validation_features.astype(np.float32))
    train_features_tensor = F.normalize(train_features_tensor, dim=-1)
    validation_features_tensor = F.normalize(validation_features_tensor, dim=-1)
    return (
        train_features_tensor,
        torch.from_numpy(train_labels.astype(np.int64)),
        validation_features_tensor,
        torch.from_numpy(validation_labels.astype(np.int64)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience-epochs", type=int, default=PATIENCE)
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience_epochs < 1:
        parser.error("max-epochs and patience-epochs must be positive")
    if not (args.cache_dir / "run-metadata.json").is_file():
        parser.error("feature cache metadata is required")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be new or empty; results are never overwritten")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_metadata_bytes = (args.cache_dir / "run-metadata.json").read_bytes()
    cache_metadata = json.loads(cache_metadata_bytes)
    if cache_metadata.get("status") != "PASS_FROZEN_FEATURE_CACHE_CREATED":
        raise ValueError("feature cache is not marked complete")
    if cache_metadata.get("sealed_audit_loaded") is not False:
        raise ValueError("sealed audit isolation check failed")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    train_x, train_y, validation_x, validation_y = _load_cache(args.cache_dir)
    if not len(train_y) or not len(validation_y):
        raise ValueError("train and validation must both contain examples")
    video_id_sets = {}
    for split in ("train", "validation"):
        video_id_sets[split] = set(
            (args.cache_dir / f"{split}-video-ids.txt")
            .read_text(encoding="ascii")
            .splitlines()
        )
    if video_id_sets["train"] & video_id_sets["validation"]:
        raise ValueError("video identity overlap across train and validation")
    train_counts = Counter(train_y.tolist())
    validation_counts = Counter(validation_y.tolist())

    results: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "cater-count-frame24-dinov2-small-readouts-v1",
        "started_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "seed": SEED,
        "task": {
            "question": "How many distinct foreground objects will be visible at frame 24?",
            "options": list(OPTIONS),
            "input_features": (
                "ordered DINOv2 CLS features for frames 17-24; "
                "readouts see 17-23 only"
            ),
            "decision_target": "count from CATER foreground mask channels 1-10 at frame 24",
            "auxiliary_target": (
                "predict normalized frozen DINOv2 CLS feature at frame 24 "
                "from frames 17-23"
            ),
            "auxiliary_loss": "cosine distance, weight 1.0, decision CE weight 1.0",
        },
        "selection": {
            "metric": "validation NLL",
            "min_delta": MIN_DELTA,
            "patience_epochs": args.patience_epochs,
            "max_epochs": args.max_epochs,
            "best_and_final_weights_kept_separately": True,
        },
        "optimizer": {
            "name": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
        },
        "data": {
            "cache_run_metadata_sha256": hashlib.sha256(cache_metadata_bytes).hexdigest(),
            "source_revision": cache_metadata["source_revision"],
            "source_inventory_sha256": cache_metadata["source_inventory_sha256"],
            "encoder_revision": cache_metadata["encoder"]["revision"],
            "encoder_checkpoint_sha256": cache_metadata["encoder"]["checkpoint_sha256"],
            "train_examples": len(train_y),
            "validation_examples": len(validation_y),
            "train_video_hashes": len(video_id_sets["train"]),
            "validation_video_hashes": len(video_id_sets["validation"]),
            "cross_split_video_hash_overlap": 0,
            "train_class_counts": {str(k): v for k, v in sorted(train_counts.items())},
            "validation_class_counts": {
                str(k): v for k, v in sorted(validation_counts.items())
            },
            "options_absent_from_train": sorted(set(OPTIONS) - set(train_counts)),
            "validation_options_absent_from_train": sorted(
                set(validation_counts) - set(train_counts)
            ),
            "train_features_sha256": cache_metadata["splits"]["train"][
                "features_sha256"
            ],
            "train_labels_sha256": cache_metadata["splits"]["train"]["labels_sha256"],
            "train_video_ids_sha256": cache_metadata["splits"]["train"][
                "video_ids_sha256"
            ],
            "validation_features_sha256": cache_metadata["splits"]["validation"][
                "features_sha256"
            ],
            "validation_labels_sha256": cache_metadata["splits"]["validation"][
                "labels_sha256"
            ],
            "validation_video_ids_sha256": cache_metadata["splits"]["validation"][
                "video_ids_sha256"
            ],
        },
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_total_memory_bytes": (
                torch.cuda.get_device_properties(device).total_memory
                if device.type == "cuda"
                else None
            ),
        },
        "models": {},
        "sealed_audit_loaded": False,
    }
    logits_by_mode: dict[str, torch.Tensor] = {}
    for mode in ("last", "mean", "lstm", "lstm_future"):
        result, logits, best_state, final_state = fit_mode(
            mode,
            train_x,
            train_y,
            validation_x,
            validation_y,
            device,
            max_epochs=args.max_epochs,
            patience_epochs=args.patience_epochs,
        )
        logits_by_mode[mode] = logits
        results["models"][mode] = result
        torch.save(best_state, args.output_dir / f"{mode}-best.pt")
        torch.save(final_state, args.output_dir / f"{mode}-final.pt")
    ensemble_probabilities = (
        logits_by_mode["lstm"].softmax(dim=-1)
        + logits_by_mode["lstm_future"].softmax(dim=-1)
    ) / 2
    ensemble_logits = ensemble_probabilities.clamp_min(1e-12).log()
    logits_by_mode["ensemble_lstm_lstm_future"] = ensemble_logits
    results["ensemble_lstm_lstm_future"] = metrics(ensemble_logits, validation_y)
    results["ensemble_definition"] = (
        "fixed equal average of two validation-NLL-selected probability vectors"
    )
    probability_arrays = {
        mode: logits.softmax(dim=-1).numpy()
        for mode, logits in logits_by_mode.items()
    }
    label_array = validation_y.numpy()
    results["paired_video_bootstrap"] = {
        "lstm_vs_last": paired_video_bootstrap(
            label_array, probability_arrays["lstm"], probability_arrays["last"]
        ),
        "lstm_vs_mean": paired_video_bootstrap(
            label_array, probability_arrays["lstm"], probability_arrays["mean"]
        ),
        "lstm_future_vs_lstm": paired_video_bootstrap(
            label_array, probability_arrays["lstm_future"], probability_arrays["lstm"]
        ),
        "ensemble_vs_best_single_by_validation_nll": paired_video_bootstrap(
            label_array,
            probability_arrays["ensemble_lstm_lstm_future"],
            probability_arrays[
                min(
                    ("last", "mean", "lstm", "lstm_future"),
                    key=lambda name: results["models"][name]["best_validation"]["nll"],
                )
            ],
        ),
    }
    results["run_seconds"] = sum(
        model["fit_seconds"] for model in results["models"].values()
    )
    results["peak_cuda_allocated_bytes"] = (
        torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    )
    code_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    effective_config = {
        key: results[key]
        for key in (
            "experiment_id",
            "seed",
            "task",
            "selection",
            "optimizer",
            "data",
            "runtime",
        )
    }
    effective_config["code_sha256"] = code_sha256
    config_path = args.output_dir / "effective-config.json"
    config_path.write_text(
        json.dumps(effective_config, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    results["effective_config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    results["code_sha256"] = code_sha256
    (args.output_dir / "training-results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "validation-predictions.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "video_id": video_id,
                    "target": int(target),
                    "predictions": {
                        mode: int(logits[index].argmax().item())
                        for mode, logits in logits_by_mode.items()
                    },
                    "probabilities": {
                        mode: [float(value) for value in logits[index].softmax(dim=-1)]
                        for mode, logits in logits_by_mode.items()
                    },
                },
                allow_nan=False,
            )
            + "\n"
            for index, (video_id, target) in enumerate(
                zip(
                    (args.cache_dir / "validation-video-ids.txt")
                    .read_text(encoding="ascii")
                    .splitlines(),
                    validation_y.tolist(),
                    strict=True,
                )
            )
        ),
        encoding="utf-8",
    )
    results["finished_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
    results_path = args.output_dir / "training-results.json"
    results_path.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    artifact_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(args.output_dir.iterdir())
        if path.is_file() and path.name != "artifact-hashes.json"
    }
    (args.output_dir / "artifact-hashes.json").write_text(
        json.dumps(artifact_hashes, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "READOUT_EXPERIMENT_COMPLETE",
                "output_dir": str(args.output_dir),
                "best_validation": {
                    name: {
                        "best_epoch": result["best_epoch"],
                        "epochs_completed": result["epochs_completed"],
                        "stop_reason": result["stop_reason"],
                        "metrics": result["best_validation"],
                    }
                    for name, result in results["models"].items()
                },
                "ensemble": results["ensemble_lstm_lstm_future"],
                "run_seconds": results["run_seconds"],
                "peak_cuda_allocated_bytes": results["peak_cuda_allocated_bytes"],
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
