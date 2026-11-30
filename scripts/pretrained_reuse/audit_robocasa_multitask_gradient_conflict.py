"""Measure shared-core task-gradient alignment on TRAIN-only OpenDrawer rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

try:
    from scripts.pretrained_reuse.fit_robocasa_shared_latent_multitask import (
        SharedLatentMultiTask,
        _fit_normalized_data,
        _load_aligned_data,
    )
    from tiny_omni_decision.decision import decision_loss
except ModuleNotFoundError:
    from fit_robocasa_shared_latent_multitask import (
        SharedLatentMultiTask,
        _fit_normalized_data,
        _load_aligned_data,
    )

    from tiny_omni_decision.decision import decision_loss


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cosine_and_norm(left, right, torch):
    left_vector = torch.cat([value.reshape(-1) for value in left if value is not None])
    right_vector = torch.cat([value.reshape(-1) for value in right if value is not None])
    left_norm = torch.linalg.vector_norm(left_vector)
    right_norm = torch.linalg.vector_norm(right_vector)
    if left_norm <= 0 or right_norm <= 0:
        return float("nan"), float(left_norm), float(right_norm)
    cosine = torch.dot(left_vector, right_vector) / (left_norm * right_norm)
    return float(cosine), float(left_norm), float(right_norm)


def audit_gradient_conflict(
    samples_dir: Path,
    feature_dir: Path,
    run_dir: Path,
    output_path: Path,
    *,
    batch_size: int = 64,
) -> dict:
    import torch

    if output_path.exists():
        raise FileExistsError(output_path)
    data = _load_aligned_data(samples_dir, feature_dir)
    normalized = _fit_normalized_data(data)
    video, state, instruction, action, future_state, future_video, _stats = normalized
    train_indices = np.flatnonzero(data["train_mask"])
    run_metadata = json.loads((run_dir / "run-metadata.json").read_text(encoding="utf-8"))
    model_path = run_dir / "action_plus_future_prediction" / "best.pt"
    if data["feature_cache_sha256"] != run_metadata["feature_cache_sha256"]:
        raise ValueError("selected run and features do not match")
    torch.set_num_threads(2)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    model_type = SharedLatentMultiTask.build(torch)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = model_type(future_state_size=future_state.shape[1])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.train()
    output_prefixes = (
        "decision_head.",
        "action_head.",
        "future_state_head.",
        "future_video_head.",
    )
    shared_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith(output_prefixes)
    ]
    parameter_names = [
        name for name, parameter in model.named_parameters() if not name.startswith(output_prefixes)
    ]
    tensor_data = {
        "video": torch.from_numpy(video[train_indices]),
        "state": torch.from_numpy(state[train_indices]),
        "instruction": torch.from_numpy(instruction[train_indices]),
        "labels": torch.from_numpy(data["labels"][train_indices]),
        "action": torch.from_numpy(action[train_indices]),
        "future_state": torch.from_numpy(future_state[train_indices]),
        "future_video": torch.from_numpy(future_video[train_indices]),
    }
    tensor_data["decision"] = tensor_data["labels"]
    tensor_data["continuous_action"] = tensor_data["action"]
    task_names = ("decision", "continuous_action", "future_state", "future_video")
    cosines = {
        f"{left}__{right}": [] for i, left in enumerate(task_names) for right in task_names[i + 1 :]
    }
    norms = {name: [] for name in task_names}
    batch_order = torch.randperm(len(train_indices), generator=torch.Generator().manual_seed(17))
    for start in range(0, len(train_indices), batch_size):
        stop = start + batch_size
        batch = batch_order[start:stop]
        inputs = tuple(tensor_data[name][batch] for name in ("video", "state", "instruction"))
        outputs = model(*inputs)
        targets = {name: tensor_data[name][batch] for name in task_names}
        losses = {
            "decision": decision_loss(outputs["decision"], targets["decision"], brier_weight=0.2)[
                0
            ],
            "continuous_action": torch.mean(
                (outputs["continuous_action"] - targets["continuous_action"]) ** 2
            ),
            "future_state": torch.mean((outputs["future_state"] - targets["future_state"]) ** 2),
            "future_video": torch.mean((outputs["future_video"] - targets["future_video"]) ** 2),
        }
        gradients = {}
        for task_index, name in enumerate(task_names):
            gradients[name] = torch.autograd.grad(
                losses[name],
                shared_parameters,
                retain_graph=task_index < len(task_names) - 1,
                allow_unused=True,
            )
            nonzero = [gradient for gradient in gradients[name] if gradient is not None]
            norm = float(torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in nonzero])))
            norms[name].append(norm)
        for pair in cosines:
            left, right = pair.split("__")
            cosine, _left_norm, _right_norm = cosine_and_norm(
                gradients[left], gradients[right], torch
            )
            cosines[pair].append(cosine)
    summary = {}
    for pair, values in cosines.items():
        finite = np.asarray(values, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        summary[pair] = {
            "batches": int(len(finite)),
            "mean_cosine": float(finite.mean()),
            "median_cosine": float(np.median(finite)),
            "negative_fraction": float(np.mean(finite < 0)),
            "min_cosine": float(finite.min()),
            "max_cosine": float(finite.max()),
            "batch_cosines": finite.tolist(),
        }
    result = {
        "schema_version": 1,
        "scope": "selected multitask checkpoint; TRAIN split only; no optimizer updates",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "sample_config_sha256": data["sample_config_sha256"],
        "feature_cache_sha256": data["feature_cache_sha256"],
        "checkpoint_sha256": sha256_file(model_path),
        "train_samples": len(train_indices),
        "train_scene_groups": len({data["records"][i]["scene_group"] for i in train_indices}),
        "batch_size": batch_size,
        "task_loss_names": task_names,
        "gradient_scope": (
            "temporal encoders, input projections, shared latent queries, "
            "cross-attention and shared feed-forward/norm parameters"
        ),
        "shared_parameter_count": sum(parameter.numel() for parameter in shared_parameters),
        "shared_parameter_names": parameter_names,
        "gradient_norms_by_task_mean": {
            name: float(np.mean(values)) for name, values in norms.items()
        },
        "pairwise_cosine": summary,
        "training_run_modified": False,
        "validation_used_for_gradients": False,
        "sealed_audit_accessed": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = audit_gradient_conflict(
        args.samples,
        args.features,
        args.run,
        args.output,
        batch_size=args.batch_size,
    )
    print(json.dumps(result["pairwise_cosine"], sort_keys=True))


if __name__ == "__main__":
    main()
