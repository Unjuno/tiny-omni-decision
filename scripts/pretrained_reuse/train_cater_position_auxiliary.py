"""Compare count-only and count-plus-future-position CATER readouts."""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.pretrained_reuse.train_cater_dinov2_count_readouts import (
    BATCH_SIZE,
    HIDDEN_DIM,
    LEARNING_RATE,
    MIN_DELTA,
    SEED,
    WEIGHT_DECAY,
    CountReadout,
    metrics,
    paired_video_bootstrap,
)

MAX_EPOCHS = 1000
PATIENCE_EPOCHS = 1000
POSITION_LOSS_WEIGHT = 1.0
OBJECT_SLOTS = 10
COORDINATES = 3


class PositionAuxiliaryReadout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.decision = CountReadout("lstm")
        self.position_head = nn.Linear(HIDDEN_DIM, OBJECT_SLOTS * COORDINATES)

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, (hidden, _) = self.decision.temporal(sequence)
        latent = hidden[-1]
        return (
            self.decision.classifier(latent),
            self.position_head(latent).reshape(-1, OBJECT_SLOTS, COORDINATES),
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for value in state.values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _visible_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    visible: torch.Tensor,
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.shape[:2] != visible.shape:
        raise ValueError("prediction, target, and visibility shapes do not align")
    per_coordinate = F.smooth_l1_loss(prediction, target, reduction="none")
    mask = visible.unsqueeze(-1).to(per_coordinate.dtype)
    per_example = (per_coordinate * mask).sum(dim=(1, 2)) / (
        visible.sum(dim=1).clamp_min(1).to(per_coordinate.dtype) * prediction.shape[-1]
    )
    return per_example.mean()


def _position_metrics(
    prediction_normalized: torch.Tensor,
    target_raw: torch.Tensor,
    visible: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> dict[str, Any]:
    target_normalized = (target_raw - mean) / std
    smooth_l1 = _visible_smooth_l1(
        prediction_normalized, target_normalized, visible
    )
    prediction_raw = prediction_normalized * std + mean
    errors = (prediction_raw - target_raw).abs()
    mask = visible.unsqueeze(-1).expand_as(errors)
    selected = errors[mask]
    if selected.numel() == 0 or not bool(torch.isfinite(selected).all().item()):
        raise ValueError("visible validation XYZ errors are empty or non-finite")
    per_axis = []
    for axis in range(COORDINATES):
        axis_errors = errors[:, :, axis][visible]
        per_axis.append(float(axis_errors.mean().item()))
    return {
        "visible_slots": int(visible.sum().item()),
        "normalized_smooth_l1": float(smooth_l1.item()),
        "xyz_mae": float(selected.mean().item()),
        "xyz_mae_by_axis": per_axis,
    }


def _evaluate(
    model: PositionAuxiliaryReadout,
    features: torch.Tensor,
    labels: torch.Tensor,
    positions: torch.Tensor,
    visibility: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_position_predictions: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(features), BATCH_SIZE):
            end = start + BATCH_SIZE
            sequence = F.normalize(features[start:end, :7].to(device), dim=-1)
            logits, position_prediction = model(sequence)
            all_logits.append(logits.cpu())
            all_position_predictions.append(position_prediction.cpu())
    logits = torch.cat(all_logits)
    position_prediction = torch.cat(all_position_predictions)
    position = _position_metrics(position_prediction, positions, visibility, mean, std)
    return {"decision": metrics(logits, labels), "position": position}, logits, position_prediction


def _load_arrays(
    feature_cache: Path, target_cache: Path
) -> tuple[torch.Tensor, ...]:
    feature_metadata_bytes = (feature_cache / "run-metadata.json").read_bytes()
    feature_metadata = json.loads(feature_metadata_bytes)
    target_metadata_path = target_cache / "position-target-metadata.json"
    target_metadata_bytes = target_metadata_path.read_bytes()
    target_metadata = json.loads(target_metadata_bytes)
    if feature_metadata.get("sealed_audit_loaded") is not False:
        raise ValueError("feature cache sealed-audit isolation check failed")
    if target_metadata.get("status") != "PASS_TARGET_CACHE_ALIGNED_TO_FROZEN_FEATURE_IDS":
        raise ValueError("position-target cache has not passed the alignment gate")
    if target_metadata["reference_feature_cache"]["metadata_sha256"] != hashlib.sha256(
        feature_metadata_bytes
    ).hexdigest():
        raise ValueError("target cache references a different feature-cache metadata file")
    arrays: dict[str, tuple[torch.Tensor, ...]] = {}
    ids_by_split = {}
    for split in ("train", "validation"):
        features = np.load(feature_cache / f"{split}-features.npy", allow_pickle=False)
        labels = np.load(feature_cache / f"{split}-labels.npy", allow_pickle=False)
        positions = np.load(target_cache / f"{split}-frame24-xyz.npy", allow_pickle=False)
        visibility = np.load(target_cache / f"{split}-frame24-visible.npy", allow_pickle=False)
        feature_ids = (feature_cache / f"{split}-video-ids.txt").read_bytes()
        target_ids = (target_cache / f"{split}-video-ids.txt").read_bytes()
        if feature_ids != target_ids:
            raise ValueError(f"{split} ordered sample IDs differ between caches")
        if features.shape != (len(labels), 8, 384):
            raise ValueError(f"unexpected {split} feature shape")
        if positions.shape != (len(labels), OBJECT_SLOTS, COORDINATES):
            raise ValueError(f"unexpected {split} position target shape")
        if visibility.shape != (len(labels), OBJECT_SLOTS):
            raise ValueError(f"unexpected {split} visibility target shape")
        if not np.array_equal(visibility.sum(axis=1), labels):
            raise ValueError(f"{split} target visibility does not reproduce count labels")
        if not np.isfinite(features).all() or not np.isfinite(positions).all():
            raise ValueError(f"non-finite {split} features or sanitized position targets")
        id_rows = feature_ids.decode("ascii").splitlines()
        ids_by_split[split] = set(id_rows)
        arrays[split] = (
            torch.from_numpy(features.astype(np.float32)),
            torch.from_numpy(labels.astype(np.int64)),
            torch.from_numpy(positions.astype(np.float32)),
            torch.from_numpy(visibility.astype(np.bool_)),
        )
    if ids_by_split["train"] & ids_by_split["validation"]:
        raise ValueError("train/validation video identity overlap")
    return (*arrays["train"], *arrays["validation"]), feature_metadata, target_metadata


def _atomic_write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fit(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    train_positions: torch.Tensor,
    train_visibility: torch.Tensor,
    validation_features: torch.Tensor,
    validation_labels: torch.Tensor,
    validation_positions: torch.Tensor,
    validation_visibility: torch.Tensor,
    device: torch.device,
    output_dir: Path,
) -> tuple[
    dict[str, Any],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
]:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    visible_train = train_positions[train_visibility]
    position_mean = visible_train.mean(dim=0)
    position_std = visible_train.std(dim=0, unbiased=False).clamp_min(1e-6)
    train_position_normalized = (train_positions - position_mean) / position_std
    model = PositionAuxiliaryReadout().to(device)
    parameters = tuple(model.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    order_generator = torch.Generator(device="cpu").manual_seed(SEED)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_nll = float("inf")
    history: list[dict[str, Any]] = []
    gradient_cosines: list[float] = []
    started = time.perf_counter()
    best_path = output_dir / "position-aux-best.pt"
    final_path = output_dir / "position-aux-final.pt"
    history_path = output_dir / "training-history.jsonl"
    if history_path.exists() or best_path.exists() or final_path.exists():
        raise FileExistsError("output contains prior attempt artifacts")

    with history_path.open("w", encoding="utf-8", newline="\n") as history_file:
        for epoch in range(1, MAX_EPOCHS + 1):
            epoch_started = time.perf_counter()
            model.train()
            order = torch.randperm(len(train_features), generator=order_generator)
            decision_loss_sum = 0.0
            position_loss_sum = 0.0
            train_correct = 0
            train_position_abs_sum = torch.zeros(COORDINATES, dtype=torch.float64)
            train_visible_slots = 0
            seen = 0
            for batch_number, start in enumerate(range(0, len(order), BATCH_SIZE)):
                indexes = order[start : start + BATCH_SIZE]
                sequence = F.normalize(train_features[indexes, :7].to(device), dim=-1)
                labels = train_labels[indexes].to(device)
                positions = train_position_normalized[indexes].to(device)
                raw_positions = train_positions[indexes].to(device)
                visible = train_visibility[indexes].to(device)
                logits, position_prediction = model(sequence)
                decision_loss = F.cross_entropy(logits, labels)
                position_loss = _visible_smooth_l1(
                    position_prediction, positions, visible
                )
                if epoch == 1 and batch_number < 8:
                    primary_gradients = torch.autograd.grad(
                        decision_loss,
                        tuple(model.decision.temporal.parameters()),
                        retain_graph=True,
                        allow_unused=True,
                    )
                    auxiliary_gradients = torch.autograd.grad(
                        position_loss,
                        tuple(model.decision.temporal.parameters()),
                        retain_graph=True,
                        allow_unused=True,
                    )
                    primary_flat = torch.cat(
                        [item.reshape(-1) for item in primary_gradients if item is not None]
                    )
                    auxiliary_flat = torch.cat(
                        [item.reshape(-1) for item in auxiliary_gradients if item is not None]
                    )
                    gradient_cosines.append(
                        float(F.cosine_similarity(primary_flat, auxiliary_flat, dim=0).item())
                    )
                loss = decision_loss + POSITION_LOSS_WEIGHT * position_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                batch_size = len(indexes)
                decision_loss_sum += float(decision_loss.detach().item()) * batch_size
                position_loss_sum += float(position_loss.detach().item()) * batch_size
                train_correct += int(logits.detach().argmax(dim=-1).eq(labels).sum().item())
                predicted_raw = (
                    position_prediction.detach() * position_std.to(device)
                    + position_mean.to(device)
                )
                abs_error = (predicted_raw - raw_positions).abs()
                train_position_abs_sum += abs_error[visible].double().sum(dim=0).cpu()
                train_visible_slots += int(visible.sum().item())
                seen += batch_size

            validation_started = time.perf_counter()
            validation_metrics, validation_logits, validation_position_prediction = _evaluate(
                model,
                validation_features,
                validation_labels,
                validation_positions,
                validation_visibility,
                position_mean,
                position_std,
                device,
            )
            validation_seconds = time.perf_counter() - validation_started
            epoch_result = {
                "epoch": epoch,
                "train_decision_ce": decision_loss_sum / max(seen, 1),
                "train_decision_accuracy": train_correct / max(seen, 1),
                "train_position_normalized_smooth_l1": position_loss_sum / max(seen, 1),
                "train_position_xyz_mae_by_axis": (
                    train_position_abs_sum / max(train_visible_slots, 1)
                ).tolist(),
                "train_visible_slots": train_visible_slots,
                "validation": validation_metrics,
                "train_seconds": time.perf_counter() - epoch_started,
                "validation_seconds": validation_seconds,
                "shared_gradient_cosine_first_8": (
                    gradient_cosines[-1] if epoch == 1 and len(gradient_cosines) <= 8 else None
                ),
            }
            history.append(epoch_result)
            history_file.write(json.dumps(epoch_result, separators=(",", ":")) + "\n")
            history_file.flush()
            if validation_metrics["decision"]["nll"] < best_nll - MIN_DELTA:
                best_nll = validation_metrics["decision"]["nll"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                torch.save(
                    {key: value.detach().cpu() for key, value in best_state.items()},
                    best_path,
                )
            if epoch % 25 == 0:
                print(
                    f"epoch={epoch} val_nll={validation_metrics['decision']['nll']:.5f} "
                    f"best_epoch={best_epoch} train_ce={epoch_result['train_decision_ce']:.5f}",
                    flush=True,
                )

    final_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    torch.save(final_state, final_path)
    model.load_state_dict(best_state)
    best_metrics, best_logits, best_position_prediction = _evaluate(
        model,
        validation_features,
        validation_labels,
        validation_positions,
        validation_visibility,
        position_mean,
        position_std,
        device,
    )
    result = {
        "seed": SEED,
        "max_epochs": MAX_EPOCHS,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "selection_metric": "validation Decision NLL",
        "best_validation": best_metrics,
        "final_validation": history[-1]["validation"],
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "total_inference_parameters_including_frozen_dinov2": 22_056_576
        + sum(parameter.numel() for parameter in parameters),
        "position_mean_train_only": position_mean.tolist(),
        "position_std_train_only": position_std.tolist(),
        "shared_gradient_cosine_first_8_batches": gradient_cosines,
        "history": history,
        "fit_seconds": time.perf_counter() - started,
        "best_state_sha256": _state_sha256(best_state),
        "final_state_sha256": _state_sha256(final_state),
    }
    return result, best_state, final_state, best_logits, best_position_prediction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-cache-dir", type=Path, required=True)
    parser.add_argument("--position-target-cache-dir", type=Path, required=True)
    parser.add_argument("--baseline-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be new or empty; artifacts are never overwritten")
    baseline_path = args.baseline_run_dir / "lstm-best.pt"
    if not baseline_path.is_file():
        parser.error("the fixed baseline best checkpoint is required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_started_utc = datetime.datetime.now(datetime.UTC).isoformat()
    run_started_wall = time.perf_counter()
    cache = _load_arrays(args.feature_cache_dir, args.position_target_cache_dir)
    (
        train_x,
        train_y,
        train_pos,
        train_visible,
        val_x,
        val_y,
        val_pos,
        val_visible,
    ) = cache[0]
    feature_metadata = cache[1]
    target_metadata = cache[2]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    source_code_sha256 = _sha256(Path(__file__))
    initial_metadata = {
        "schema_version": 1,
        "id": "cater-count-position-aux-dinov2-small-v1",
        "status": "RUNNING",
        "started_utc": run_started_utc,
        "seed": SEED,
        "max_epochs": MAX_EPOCHS,
        "patience_epochs": PATIENCE_EPOCHS,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "decision_loss": "cross_entropy, weight 1.0",
            "position_loss": "per-video visible-slot mean normalized SmoothL1, weight 1.0",
        },
        "feature_cache_metadata_sha256": _sha256(
            args.feature_cache_dir / "run-metadata.json"
        ),
        "position_target_metadata_sha256": _sha256(
            args.position_target_cache_dir / "position-target-metadata.json"
        ),
        "baseline_checkpoint_sha256": _sha256(baseline_path),
        "source_code_sha256": source_code_sha256,
        "device": str(device),
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "sealed_audit_loaded": False,
    }
    _atomic_write_json(args.output_dir / "run-metadata.json", initial_metadata)

    baseline = CountReadout("lstm").to(device)
    baseline_state = torch.load(baseline_path, map_location=device, weights_only=True)
    baseline.load_state_dict(baseline_state)
    baseline.eval()
    with torch.inference_mode():
        baseline_logits = []
        for start in range(0, len(val_x), BATCH_SIZE):
            sequence = F.normalize(val_x[start : start + BATCH_SIZE, :7].to(device), dim=-1)
            logits, _ = baseline(sequence)
            baseline_logits.append(logits.cpu())
    baseline_logits_tensor = torch.cat(baseline_logits)

    results, best_state, final_state, best_logits, best_position_prediction = fit(
        train_x,
        train_y,
        train_pos,
        train_visible,
        val_x,
        val_y,
        val_pos,
        val_visible,
        device,
        args.output_dir,
    )
    model = PositionAuxiliaryReadout().to(device)
    model.load_state_dict(best_state)
    with torch.inference_mode():
        reload_logits = []
        reload_positions = []
        for start in range(0, len(val_x), BATCH_SIZE):
            sequence = F.normalize(val_x[start : start + BATCH_SIZE, :7].to(device), dim=-1)
            logits, positions = model(sequence)
            reload_logits.append(logits.cpu())
            reload_positions.append(positions.cpu())
    reload_logits_tensor = torch.cat(reload_logits)
    reload_position_tensor = torch.cat(reload_positions)
    if not torch.equal(best_logits, reload_logits_tensor):
        raise ValueError("best checkpoint save/reload Decision logits differ")
    if not torch.equal(best_position_prediction, reload_position_tensor):
        raise ValueError("best checkpoint save/reload XYZ predictions differ")

    best_probs = best_logits.softmax(dim=-1).numpy()
    baseline_probs = baseline_logits_tensor.softmax(dim=-1).numpy()
    output_predictions = args.output_dir / "validation-predictions.jsonl"
    positions_mean = torch.tensor(results["position_mean_train_only"], dtype=torch.float32)
    positions_std = torch.tensor(results["position_std_train_only"], dtype=torch.float32)
    with output_predictions.open("w", encoding="utf-8", newline="\n") as handle:
        ids = (args.feature_cache_dir / "validation-video-ids.txt").read_text(
            encoding="ascii"
        ).splitlines()
        raw_predictions = best_position_prediction * positions_std + positions_mean
        for index, video_id in enumerate(ids):
            row = {
                "video_id": video_id,
                "target": int(val_y[index]),
                "prediction": int(best_logits[index].argmax()),
                "probabilities": best_probs[index].tolist(),
                "visible_slots": val_visible[index].tolist(),
                "position_target_xyz": val_pos[index].tolist(),
                "position_prediction_xyz": raw_predictions[index].tolist(),
            }
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    results.update(
        {
            "schema_version": 1,
            "experiment_id": "cater-count-position-aux-dinov2-small-v1",
            "started_utc": run_started_utc,
            "data": {
                "feature_cache_metadata_sha256": _sha256(
                    args.feature_cache_dir / "run-metadata.json"
                ),
                "position_target_metadata_sha256": _sha256(
                    args.position_target_cache_dir / "position-target-metadata.json"
                ),
                "train_examples": len(train_y),
                "validation_examples": len(val_y),
                "train_video_ids_sha256": feature_metadata["splits"]["train"][
                    "video_ids_sha256"
                ],
                "validation_video_ids_sha256": feature_metadata["splits"]["validation"][
                    "video_ids_sha256"
                ],
                "source_revision": feature_metadata["source_revision"],
                "encoder_revision": feature_metadata["encoder"]["revision"],
                "encoder_parameters": 22_056_576,
                "position_target_split_id_parity": "exact ordered IDs",
                "sealed_audit_loaded": False,
            },
            "optimizer": {
                "name": "AdamW",
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "batch_size": BATCH_SIZE,
                "decision_loss": "cross_entropy, weight 1.0",
                "position_loss": "per-video visible-slot mean normalized SmoothL1, weight 1.0",
            },
            "selection": {
                "max_epochs": MAX_EPOCHS,
                "patience_epochs": PATIENCE_EPOCHS,
                "metric": "validation Decision NLL",
                "min_delta": MIN_DELTA,
                "best_and_final_weights_separate": True,
                "baseline_best_checkpoint_is_read_only": str(baseline_path),
            },
            "baseline": {
                "checkpoint_sha256": _sha256(baseline_path),
                "validation_metrics": metrics(baseline_logits_tensor, val_y),
                "comparison": paired_video_bootstrap(
                    val_y.numpy(), best_probs, baseline_probs
                ),
                "validation_is_selection_exposed": True,
            },
            "runtime": {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "device": str(device),
                "cuda_device": (
                    torch.cuda.get_device_name(device) if device.type == "cuda" else None
                ),
                "peak_cuda_allocated_bytes": (
                    torch.cuda.max_memory_allocated() if device.type == "cuda" else None
                ),
            },
            "validation_predictions_sha256": _sha256(output_predictions),
            "position_target_cache_metadata": target_metadata,
            "source_code_sha256": source_code_sha256,
            "status": "PASS_COMPLETED" if len(results["history"]) == MAX_EPOCHS else "INCOMPLETE",
            "finished_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "run_seconds_including_baseline_eval": time.perf_counter() - run_started_wall,
        }
    )
    _atomic_write_json(args.output_dir / "training-results.json", results)
    initial_metadata.update(
        {
            "status": results["status"],
            "finished_utc": results["finished_utc"],
            "best_epoch": results["best_epoch"],
            "best_decision_validation_nll": results["best_validation"]["decision"]["nll"],
        }
    )
    _atomic_write_json(args.output_dir / "run-metadata.json", initial_metadata)
    effective_config = {
        key: results[key]
        for key in ("experiment_id", "data", "optimizer", "selection", "runtime", "seed")
    }
    effective_config["source_code_sha256"] = results["source_code_sha256"]
    _atomic_write_json(args.output_dir / "effective-config.json", effective_config)
    hashes = {
        path.name: _sha256(path)
        for path in sorted(args.output_dir.iterdir())
        if path.is_file() and path.name != "artifact-hashes.json"
    }
    _atomic_write_json(args.output_dir / "artifact-hashes.json", hashes)
    print(
        json.dumps(
            {
                "status": results["status"],
                "best_epoch": results["best_epoch"],
                "best_validation": results["best_validation"],
                "baseline": results["baseline"]["validation_metrics"],
                "paired": results["baseline"]["comparison"],
                "run_seconds": results["fit_seconds"],
                "peak_cuda_allocated_bytes": results["runtime"]["peak_cuda_allocated_bytes"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
