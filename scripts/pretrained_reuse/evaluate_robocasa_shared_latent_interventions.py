"""Evaluate fixed input-ablation controls on the selected OpenDrawer model."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

try:
    from scripts.pretrained_reuse.fit_robocasa_open_drawer_decision import (
        OPTION_IDS,
        _group_bootstrap_difference,
        decision_metrics,
    )
    from scripts.pretrained_reuse.fit_robocasa_shared_latent_multitask import (
        SharedLatentMultiTask,
        _fit_normalized_data,
        _load_aligned_data,
    )
except ModuleNotFoundError:
    from fit_robocasa_open_drawer_decision import (
        OPTION_IDS,
        _group_bootstrap_difference,
        decision_metrics,
    )
    from fit_robocasa_shared_latent_multitask import (
        SharedLatentMultiTask,
        _fit_normalized_data,
        _load_aligned_data,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _predict(torch, model, video, state, instruction):
    model.eval()
    with torch.inference_mode():
        logits = model(
            torch.from_numpy(video), torch.from_numpy(state), torch.from_numpy(instruction)
        )["decision"].float()
        return torch.softmax(logits, dim=-1).cpu().numpy()


def evaluate_interventions(
    samples_dir: Path,
    feature_dir: Path,
    run_dir: Path,
    output_path: Path,
) -> dict:
    import torch

    if output_path.exists():
        raise FileExistsError(output_path)
    prediction_path = output_path.with_name(output_path.stem + "-predictions.jsonl")
    if prediction_path.exists():
        raise FileExistsError(prediction_path)
    metadata = json.loads((run_dir / "run-metadata.json").read_text(encoding="utf-8"))
    model_path = run_dir / "action_plus_future_prediction" / "best.pt"
    data = _load_aligned_data(samples_dir, feature_dir)
    if (
        data["sample_config_sha256"] != metadata["sample_config_sha256"]
        or data["feature_cache_sha256"] != metadata["feature_cache_sha256"]
    ):
        raise ValueError("input data hashes differ from selected run")
    (
        video,
        state,
        instruction,
        action,
        future_state,
        future_video,
        stats,
    ) = _fit_normalized_data(data)
    validation_indices = np.flatnonzero(data["validation_mask"])
    active_state_dim_count = len(stats["future_state_active_dims"])
    model_type = SharedLatentMultiTask.build(torch)
    model = model_type(future_state_size=active_state_dim_count)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if checkpoint["arm"] != "action_plus_future_prediction":
        raise ValueError("wrong model arm loaded")
    x_video = video[validation_indices].copy()
    x_state = state[validation_indices].copy()
    x_instruction = instruction[validation_indices].copy()
    labels = data["labels"][validation_indices]
    conditions = {"full": (x_video, x_state, x_instruction)}
    for name, which in (
        ("video_zeroed", "video"),
        ("state_zeroed", "state"),
        ("instruction_zeroed", "instruction"),
    ):
        altered = [x_video.copy(), x_state.copy(), x_instruction.copy()]
        altered[{"video": 0, "state": 1, "instruction": 2}[which]][:] = 0
        conditions[name] = tuple(altered)
    shuffled_video = x_video.copy()
    rows = [data["records"][i] for i in validation_indices]
    rng = np.random.default_rng(17)
    for instruction_text in sorted({row["instruction"] for row in rows}):
        local = np.flatnonzero(np.asarray([row["instruction"] for row in rows]) == instruction_text)
        if len(local) > 1:
            shuffled_video[local] = x_video[rng.permutation(local)]
    conditions["video_shuffled_within_instruction"] = (
        shuffled_video,
        x_state,
        x_instruction,
    )
    probabilities = {name: _predict(torch, model, *inputs) for name, inputs in conditions.items()}
    metrics = {name: decision_metrics(labels, values) for name, values in probabilities.items()}
    groups = [row["scene_group"] for row in rows]
    bootstrap = {
        name: _group_bootstrap_difference(
            labels,
            probabilities["full"],
            probabilities[name],
            groups,
            repetitions=2_000,
            seed=17,
        )
        for name in conditions
        if name != "full"
    }
    result = {
        "schema_version": 1,
        "selected_model_sha256": sha256_file(model_path),
        "run_metadata_sha256": sha256_file(run_dir / "run-metadata.json"),
        "feature_cache_sha256": data["feature_cache_sha256"],
        "sample_config_sha256": data["sample_config_sha256"],
        "device": "cpu",
        "gpu_used": False,
        "validation_samples": len(validation_indices),
        "validation_scenes": len(set(groups)),
        "method": "fixed zero-to-train-mean and within-instruction video permutation interventions",
        "metrics": metrics,
        "paired_scene_bootstrap_full_minus_control": bootstrap,
        "limitation": (
            "validation was used for checkpoint selection and is exposed development "
            "evidence; interventions may be out of distribution"
        ),
        "sealed_audit_accessed": False,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_rows = []
    for i, row in enumerate(rows):
        prediction_rows.append(
            {
                "sample_id": row["sample_id"],
                "scene_group": row["scene_group"],
                "gold_option_id": OPTION_IDS[int(labels[i])],
                "conditions": {
                    name: dict(zip(OPTION_IDS, values[i].tolist(), strict=True))
                    for name, values in probabilities.items()
                },
            }
        )
    prediction_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in prediction_rows),
        encoding="utf-8",
    )
    result["prediction_file"] = str(prediction_path)
    result["prediction_file_sha256"] = sha256_file(prediction_path)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_interventions(args.samples, args.features, args.run, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "metrics": {
                    name: {
                        "accuracy": values["accuracy"],
                        "nll": values["nll"],
                    }
                    for name, values in result["metrics"].items()
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
