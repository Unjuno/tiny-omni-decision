"""Measure separate-loss gradients on the frozen RoboCasa TRAIN groups only."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from scripts.train_robocasa_temporal_decision_probe import (
    SEED,
    STAGE_CLASSES,
    TemporalDecisionNet,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_id_sha256(sample_ids: list[str]) -> str:
    return hashlib.sha256(("\n".join(sample_ids) + "\n").encode("utf-8")).hexdigest()


def gradient_cosine_and_norms(
    stage_gradient: tuple[torch.Tensor, ...],
    auxiliary_gradient: tuple[torch.Tensor, ...],
) -> dict[str, float]:
    stage = torch.cat([value.detach().reshape(-1).to(torch.float64) for value in stage_gradient])
    auxiliary = torch.cat(
        [value.detach().reshape(-1).to(torch.float64) for value in auxiliary_gradient]
    )
    stage_norm = torch.linalg.vector_norm(stage)
    auxiliary_norm = torch.linalg.vector_norm(auxiliary)
    denominator = stage_norm * auxiliary_norm
    cosine = (
        torch.dot(stage, auxiliary) / denominator
        if denominator > 0
        else torch.tensor(float("nan"))
    )
    return {
        "cosine": float(cosine),
        "stage_gradient_l2": float(stage_norm),
        "auxiliary_gradient_l2": float(auxiliary_norm),
    }


def _named_shared_parameters(
    model: TemporalDecisionNet,
) -> dict[str, tuple[torch.nn.Parameter, ...]]:
    module_names = (
        "video_projection",
        "state_projection",
        "video_to_state",
        "state_to_video",
        "fusion",
        "recurrent",
    )
    modules = {name: tuple(getattr(model, name).parameters()) for name in module_names}
    if any(not params for params in modules.values()):
        raise ValueError("model is missing a shared cross-attention/LSTM module")
    return modules


def _summary(values: list[float]) -> dict[str, float | int]:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if not len(finite):
        raise ValueError("gradient diagnostic produced no finite values")
    return {
        "groups": int(len(finite)),
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "negative_fraction": float((finite < 0).mean()),
        "q10": float(np.quantile(finite, 0.10)),
        "q90": float(np.quantile(finite, 0.90)),
    }


def _measure_model(
    model: TemporalDecisionNet,
    *,
    video: torch.Tensor,
    state: torch.Tensor,
    stage_targets: torch.Tensor,
    auxiliary_targets: torch.Tensor,
    groups: np.ndarray,
) -> dict[str, Any]:
    model.eval()
    modules = _named_shared_parameters(model)
    all_parameters = tuple(parameter for params in modules.values() for parameter in params)
    rows: list[dict[str, Any]] = []
    pooled_stage: list[torch.Tensor] | None = None
    pooled_auxiliary: list[torch.Tensor] | None = None
    for group in np.unique(groups):
        indexes_np = np.flatnonzero(groups == group)
        indexes = torch.from_numpy(indexes_np).long()
        inputs = {
            "video": video[indexes],
            "state": state[indexes],
            "task_one_hot": torch.zeros((len(indexes), 17), dtype=torch.float32),
            "progress": torch.zeros(len(indexes), dtype=torch.float32),
        }
        stage_logits, auxiliary_logits, _ = model(**inputs)
        stage_loss = F.cross_entropy(stage_logits, stage_targets[indexes])
        auxiliary_loss = F.cross_entropy(auxiliary_logits, auxiliary_targets[indexes])
        stage_gradients = torch.autograd.grad(stage_loss, all_parameters, retain_graph=True)
        auxiliary_gradients = torch.autograd.grad(auxiliary_loss, all_parameters)
        total = gradient_cosine_and_norms(stage_gradients, auxiliary_gradients)
        per_module: dict[str, Any] = {}
        offset = 0
        for name, parameters in modules.items():
            count = len(parameters)
            per_module[name] = gradient_cosine_and_norms(
                stage_gradients[offset : offset + count],
                auxiliary_gradients[offset : offset + count],
            )
            offset += count
        rows.append(
            {
                "group_id": str(group),
                "examples": int(len(indexes_np)),
                "unique_stage_labels": int(torch.unique(stage_targets[indexes]).numel()),
                "auxiliary_positive": int((auxiliary_targets[indexes] == 1).sum()),
                "auxiliary_negative": int((auxiliary_targets[indexes] == 0).sum()),
                **total,
                "modules": per_module,
            }
        )
        if pooled_stage is None:
            pooled_stage = [torch.zeros_like(value) for value in stage_gradients]
            pooled_auxiliary = [torch.zeros_like(value) for value in auxiliary_gradients]
        for aggregate, gradient in zip(pooled_stage, stage_gradients, strict=True):
            aggregate.add_(gradient, alpha=len(indexes_np) / len(groups))
        for aggregate, gradient in zip(pooled_auxiliary, auxiliary_gradients, strict=True):
            aggregate.add_(gradient, alpha=len(indexes_np) / len(groups))
    assert pooled_stage is not None and pooled_auxiliary is not None
    module_summaries: dict[str, Any] = {}
    for name in modules:
        module_summaries[name] = _summary([row["modules"][name]["cosine"] for row in rows])
    return {
        "group_weighted_cosine": gradient_cosine_and_norms(pooled_stage, pooled_auxiliary),
        "group_macro_cosine": _summary([row["cosine"] for row in rows]),
        "per_module_group_macro_cosine": module_summaries,
        "groups": rows,
    }


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-metadata", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-metadata", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _args()
    paths = {
        key: value.resolve(strict=True)
        for key, value in vars(args).items()
        if key != "output"
    }
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {output}")
    if torch.cuda.is_initialized():
        raise RuntimeError("this audit must run before CUDA initialization")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    feature_metadata = json.loads(paths["feature_metadata"].read_text(encoding="utf-8"))
    run_metadata = json.loads(paths["run_metadata"].read_text(encoding="utf-8"))
    if config["seed"] != SEED or config["training"]["auxiliary_loss_weight"] != 1.0:
        raise ValueError("audit expects the frozen seed-17, unit-weight experiment config")
    if feature_metadata.get("status") != "PASS_FROZEN_VIDEO_AND_STATE_FEATURE_EXTRACTION":
        raise ValueError("feature cache is not the registered frozen extraction")
    if run_metadata.get("status") != "COMPLETED_VALIDATION_SELECTED_DEVELOPMENT_READOUTS":
        raise ValueError("run metadata is not a completed registered readout run")
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    if hashes["features"] != run_metadata["feature_sha256"]:
        raise ValueError("feature cache hash differs from the readout receipt")
    if hashes["feature_metadata"] != run_metadata["feature_metadata_sha256"]:
        raise ValueError("feature metadata hash differs from the readout receipt")
    if hashes["config"] != run_metadata["config_sha256"]:
        raise ValueError("config hash differs from the readout receipt")
    best = run_metadata["candidates"]["cross_attention_multitask"]
    if best["checkpoint"] != paths["checkpoint"].name:
        raise ValueError("checkpoint filename differs from the recorded selected checkpoint")

    with np.load(paths["features"], allow_pickle=False) as arrays:
        train_video = arrays["train_video_features"].astype(np.float32, copy=True)
        train_state = arrays["train_state_features"].astype(np.float32, copy=True)
        raw_stages = arrays["train_stage_targets"].astype(np.int64, copy=True)
        auxiliary_targets = arrays["train_gripper_change_targets"].astype(np.int64, copy=True)
        groups = arrays["train_group_ids"].astype(str, copy=True)
        sample_ids = arrays["train_sample_ids"].astype(str, copy=True)
    sample_order_sha256 = ordered_id_sha256(sample_ids.tolist())
    if sample_order_sha256 != config["source"]["split_ids_sha256"]["train"]:
        raise ValueError("TRAIN sample order differs from the fixed split manifest")
    if sample_order_sha256 != feature_metadata["sample_id_order_sha256"]["train"]:
        raise ValueError("TRAIN sample order differs from frozen feature metadata")
    if len(set(sample_ids.tolist())) != len(sample_ids):
        raise ValueError("TRAIN sample IDs are not unique")
    if len(sample_ids) != run_metadata["train_examples"]:
        raise ValueError("TRAIN row count differs from the run receipt")
    if len(np.unique(groups)) != run_metadata["training_groups"]:
        raise ValueError("TRAIN group count differs from the run receipt")
    stage_index = {label: index for index, label in enumerate(STAGE_CLASSES)}
    if not set(np.unique(raw_stages)) <= set(stage_index):
        raise ValueError("TRAIN stage targets contain an unknown label")
    stage_targets = np.asarray([stage_index[value] for value in raw_stages], dtype=np.int64)
    mean = train_video.mean(axis=(0, 1), keepdims=True)
    std = train_video.std(axis=(0, 1), keepdims=True)
    std[std < 1e-6] = 1.0
    train_video = (train_video - mean) / std
    state_mean = train_state.mean(axis=(0, 1), keepdims=True)
    state_std = train_state.std(axis=(0, 1), keepdims=True)
    state_std[state_std < 1e-6] = 1.0
    train_state = (train_state - state_mean) / state_std
    video_tensor = torch.from_numpy(train_video)
    state_tensor = torch.from_numpy(train_state)
    stage_tensor = torch.from_numpy(stage_targets).long()
    auxiliary_tensor = torch.from_numpy(auxiliary_targets).long()

    started_at = datetime.now(UTC)
    start_time = time.perf_counter()
    results: dict[str, Any] = {}
    for label, state_dict in (
        ("seed17_initialization", None),
        ("validation_selected_checkpoint_train_diagnostic", torch.load(
            paths["checkpoint"], map_location="cpu", weights_only=True
        )),
    ):
        torch.manual_seed(SEED)
        model = TemporalDecisionNet(
            "cross_attention_multitask", multitask=True, task_count=17
        )
        if state_dict is not None:
            model.load_state_dict(state_dict, strict=True)
        results[label] = _measure_model(
            model,
            video=video_tensor,
            state=state_tensor,
            stage_targets=stage_tensor,
            auxiliary_targets=auxiliary_tensor,
            groups=groups,
        )
        del model
    elapsed = time.perf_counter() - start_time
    output.mkdir(parents=True, exist_ok=False)
    payload: dict[str, Any] = {
        "status": "PASS_TRAIN_ONLY_SHARED_WEIGHT_GRADIENT_DIAGNOSTIC",
        "scope": (
            "TRAIN split only; no validation labels/features, sealed audit, new fit, "
            "or optimizer updates"
        ),
        "source_commit": "c082ec0bccd10555119f8e38595ea813729e26ff",
        "seed": SEED,
        "feature_sha256": hashes["features"],
        "feature_metadata_sha256": hashes["feature_metadata"],
        "config_sha256": hashes["config"],
        "run_metadata_sha256": hashes["run_metadata"],
        "selected_checkpoint_sha256": hashes["checkpoint"],
        "audit_script_sha256": sha256_file(Path(__file__).resolve()),
        "train_sample_id_order_sha256": sample_order_sha256,
        "train_examples": int(len(sample_ids)),
        "train_groups": int(len(np.unique(groups))),
        "train_auxiliary_positive": int(auxiliary_targets.sum()),
        "train_auxiliary_negative": int((auxiliary_targets == 0).sum()),
        "shared_parameters": [
            "video_projection",
            "state_projection",
            "video_to_state",
            "state_to_video",
            "fusion",
            "recurrent",
        ],
        "excluded_parameters": ["stage_head", "gripper_head"],
        "selected_checkpoint_best_epoch": best["best_epoch"],
        "selected_checkpoint_selection": best["selector"],
        "measurements": results,
        "environment": {
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": datetime.now(UTC).isoformat(),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "device": "cpu",
            "cuda_initialized": torch.cuda.is_initialized(),
            "wall_seconds": elapsed,
        },
        "interpretation_limit": (
            "Gradient similarity on one simulated task-family TRAIN corpus is not model quality, "
            "generalization, or evidence for a multimodal product architecture. The selected "
            "checkpoint "
            "was chosen using an already exposed 15-group validation set."
        ),
    }
    output_path = output / "gradient-audit.json"
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"output": str(output_path), "sha256": sha256_file(output_path), "seconds": elapsed}
        )
    )


if __name__ == "__main__":
    main()
