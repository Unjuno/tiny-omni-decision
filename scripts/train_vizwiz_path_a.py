"""Train small fixed-budget readouts over the frozen VizWiz feature cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from tiny_omni_decision.vizwiz_path_a import (
    VizWizFusionReadout,
    classification_metrics,
    equal_group_sample_weights,
    grouped_bootstrap_delta,
    image_derangement,
)

SEED = 17
EPOCHS = 8
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MODES = ("text_only", "image_only", "paired")
CROWD_STATUSES = {0: "agree", 1: "conflict", 2: "tie"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_feature_cache(feature_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    metadata_path = feature_dir / "feature-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "FEATURES_READY_NO_FIT":
        raise ValueError("feature cache is incomplete or has already been used")
    arrays = {}
    for name, expected_hash in metadata["feature_file_sha256"].items():
        path = feature_dir / name
        if _sha256_file(path) != expected_hash:
            raise ValueError(f"feature cache hash mismatch: {name}")
        with np.load(path, allow_pickle=False) as source:
            for key in source.files:
                arrays[f"{Path(name).stem}:{key}"] = source[key].copy()
    expected_assets = metadata["unique_image_assets"]
    image_tokens = arrays["image-features:spatial_tokens"]
    if image_tokens.shape != (expected_assets, 17, 384):
        raise ValueError("image feature cache has an unexpected shape")
    if not np.isfinite(image_tokens).all():
        raise ValueError("image feature cache contains nonfinite values")
    question_vectors = arrays["question-features:cls_features"]
    if question_vectors.shape != (metadata["unique_exact_question_strings"], 384):
        raise ValueError("question feature cache has an unexpected shape")
    if not np.isfinite(question_vectors).all():
        raise ValueError("question feature cache contains nonfinite values")
    return metadata, arrays


def _validate_rows(rows: dict[str, np.ndarray], expected_rows: int) -> None:
    lengths = {len(value) for value in rows.values()}
    if lengths != {expected_rows}:
        raise ValueError("feature row arrays have inconsistent lengths")
    if not np.isin(rows["target"], [0, 1]).all():
        raise ValueError("feature rows contain a nonbinary target")
    if set(rows["crowd_status"].tolist()) - set(CROWD_STATUSES):
        raise ValueError("feature rows contain an unknown crowd status")


def soft_vote_targets(crowd_unanswerable_votes: np.ndarray) -> np.ndarray:
    """Return [unanswerable, answerable] crowd-vote proportions for each row."""
    votes = np.asarray(crowd_unanswerable_votes)
    if (
        votes.ndim != 1
        or not np.issubdtype(votes.dtype, np.integer)
        or not np.isin(votes, np.arange(11)).all()
    ):
        raise ValueError("crowd vote counts must be a 1-D integer array in [0, 10]")
    unanswerable = votes.astype(np.float32) / 10.0
    return np.column_stack((unanswerable, 1.0 - unanswerable))


def crowd_vote_metrics(probabilities: np.ndarray, crowd_votes: np.ndarray) -> dict[str, float]:
    """Score probability of answerable against the train-only vote proportion."""
    probs = np.asarray(probabilities, dtype=np.float64)
    votes = np.asarray(crowd_votes)
    if (
        probs.ndim != 2
        or probs.shape[1] != 2
        or votes.shape != (len(probs),)
        or not np.isfinite(probs).all()
        or np.any(probs < 0)
        or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        or not np.issubdtype(votes.dtype, np.integer)
        or not np.isin(votes, np.arange(11)).all()
    ):
        raise ValueError("invalid probabilities or crowd vote counts")
    target = 1.0 - votes.astype(np.float64) / 10.0
    predicted = probs[:, 1]
    cross_entropy = -(
        target * np.log(np.clip(predicted, 1e-12, 1.0))
        + (1.0 - target) * np.log(np.clip(1.0 - predicted, 1e-12, 1.0))
    )
    brier = np.square(predicted - target)
    ece = 0.0
    for lower in np.linspace(0.0, 1.0, 16)[:-1]:
        upper = lower + 1.0 / 15
        selected = (predicted > lower) & (predicted <= upper)
        if selected.any():
            ece += selected.mean() * abs(predicted[selected].mean() - target[selected].mean())
    return {
        "crowd_vote_cross_entropy": float(cross_entropy.mean()),
        "crowd_vote_brier": float(brier.mean()),
        "crowd_vote_ece_15": float(ece),
        "mean_crowd_answerable_vote_fraction": float(target.mean()),
    }


def _evaluate(
    model: VizWizFusionReadout,
    *,
    mode: str,
    image_features: torch.Tensor,
    question_features: torch.Tensor,
    rows: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities = []
    gates = []
    with torch.inference_mode():
        for start in range(0, len(rows["target"]), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(rows["target"]))
            image_index = torch.as_tensor(rows["image_index"][start:end], device=device)
            question_index = torch.as_tensor(rows["question_index"][start:end], device=device)
            q = question_features[question_index]
            image = image_features[image_index]
            logits, gate = model(q, image, mode=mode)
            probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
            gates.append(gate.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(gates)


def _train_mode(
    *,
    mode: str,
    image_features: torch.Tensor,
    question_features: torch.Tensor,
    train_rows: dict[str, np.ndarray],
    validation_rows: dict[str, np.ndarray],
    device: torch.device,
    output: Path,
    sample_weights: np.ndarray | None = None,
    sampling_policy: str = "row_uniform",
    soft_targets: np.ndarray | None = None,
) -> tuple[VizWizFusionReadout, list[dict[str, Any]], int, np.ndarray, np.ndarray]:
    torch.manual_seed(SEED)
    model = VizWizFusionReadout().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    target_train = torch.as_tensor(train_rows["target"], device=device)
    soft_target_train = (
        torch.as_tensor(soft_targets, device=device) if soft_targets is not None else None
    )
    if soft_target_train is not None and (
        soft_target_train.shape != (len(target_train), 2)
        or not torch.isfinite(soft_target_train).all()
        or torch.any(soft_target_train < 0)
        or not torch.allclose(
            soft_target_train.sum(dim=1),
            torch.ones_like(soft_target_train[:, 0]),
            atol=1e-6,
        )
    ):
        raise ValueError("soft targets must be finite two-class probability rows")
    weights_train = (
        torch.as_tensor(sample_weights, device=device) if sample_weights is not None else None
    )
    rng = np.random.default_rng(SEED)
    best_nll = float("inf")
    best_epoch = 0
    best_probabilities = None
    best_gates = None
    history = []
    best_path = output / f"{mode}-best.pt"
    final_path = output / f"{mode}-final.pt"
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(target_train))
        model.train()
        loss_sum = 0.0
        gradient_norms = []
        for start in range(0, len(order), BATCH_SIZE):
            batch_indices = order[start : start + BATCH_SIZE]
            index = torch.as_tensor(batch_indices, device=device)
            image_index = torch.as_tensor(train_rows["image_index"][batch_indices], device=device)
            question_index = torch.as_tensor(
                train_rows["question_index"][batch_indices], device=device
            )
            q = question_features[question_index]
            image = image_features[image_index]
            logits, _ = model(q, image, mode=mode)
            if soft_target_train is None:
                per_example_loss = F.cross_entropy(logits, target_train[index], reduction="none")
            else:
                per_example_loss = -(
                    soft_target_train[index] * F.log_softmax(logits, dim=-1)
                ).sum(dim=1)
            if weights_train is None:
                loss = per_example_loss.mean()
            else:
                batch_weights = weights_train[index]
                loss = (per_example_loss * batch_weights).sum() / batch_weights.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss in {mode} epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm) or any(
                parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            ):
                raise FloatingPointError(f"nonfinite gradient in {mode} epoch {epoch}")
            optimizer.step()
            gradient_norms.append(float(grad_norm.detach()))
            loss_sum += float(loss.detach()) * len(batch_indices)

        train_probabilities, _ = _evaluate(
            model,
            mode=mode,
            image_features=image_features,
            question_features=question_features,
            rows=train_rows,
            device=device,
        )
        validation_probabilities, validation_gates = _evaluate(
            model,
            mode=mode,
            image_features=image_features,
            question_features=question_features,
            rows=validation_rows,
            device=device,
        )
        train_metrics = classification_metrics(train_probabilities, train_rows["target"])
        validation_metrics = classification_metrics(
            validation_probabilities, validation_rows["target"]
        )
        record = {
            "epoch": epoch,
            "sampling_policy": sampling_policy,
            "train_ce": loss_sum / len(target_train),
            "train_metrics_in_sample": train_metrics,
            "validation_metrics": validation_metrics,
            "gradient_norm_mean": float(np.mean(gradient_norms)),
        }
        history.append(record)
        torch.save(
            {key: value.detach().cpu() for key, value in model.state_dict().items()},
            final_path,
        )
        if validation_metrics["nll"] < best_nll:
            best_nll = validation_metrics["nll"]
            best_epoch = epoch
            best_probabilities = validation_probabilities.copy()
            best_gates = validation_gates.copy()
            torch.save(
                {key: value.detach().cpu() for key, value in model.state_dict().items()},
                best_path,
            )
        (output / f"{mode}-history.json").write_text(
            json.dumps(history, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "mode": mode,
                    "epoch": epoch,
                    "validation": validation_metrics,
                    "best_epoch": best_epoch,
                }
            ),
            flush=True,
        )

    if best_probabilities is None or best_gates is None:
        raise RuntimeError(f"no validation checkpoint selected for {mode}")
    model.load_state_dict(torch.load(best_path, weights_only=True, map_location=device))
    reloaded_probabilities, reloaded_gates = _evaluate(
        model,
        mode=mode,
        image_features=image_features,
        question_features=question_features,
        rows=validation_rows,
        device=device,
    )
    if not np.array_equal(best_probabilities, reloaded_probabilities):
        raise AssertionError(f"best checkpoint reload changed {mode} probabilities")
    if not np.array_equal(best_gates, reloaded_gates):
        raise AssertionError(f"best checkpoint reload changed {mode} gates")
    return model, history, best_epoch, reloaded_probabilities, reloaded_gates


def _metrics_by_group(
    probabilities: np.ndarray,
    rows: dict[str, np.ndarray],
    group_key: str,
    names: dict[int, str],
) -> dict[str, dict[str, Any]]:
    output = {}
    for value, label in names.items():
        selected = rows[group_key] == value
        if selected.any():
            output[label] = {
                "count": int(selected.sum()),
                **classification_metrics(probabilities[selected], rows["target"][selected]),
            }
    return output


def _write_predictions(
    path: Path,
    probabilities: np.ndarray,
    rows: dict[str, np.ndarray],
    image_hashes: np.ndarray,
    *,
    condition: str,
    use_image: bool = True,
) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for index, probability in enumerate(probabilities):
            record = {
                "row_index": index,
                "question_group_sha256": str(rows["question_group_sha256"][index]),
                "image_asset_sha256": (
                    str(image_hashes[rows["image_index"][index]]) if use_image else None
                ),
                "condition": condition,
                "target": "answerable" if rows["target"][index] == 1 else "unanswerable",
                "option_order": ["unanswerable", "answerable"],
                "probabilities": [float(value) for value in probability],
            }
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument(
        "--sampling-policy",
        choices=("row_uniform", "question_group_uniform"),
        default="row_uniform",
    )
    parser.add_argument(
        "--target-policy",
        choices=("publisher_binary", "crowd_vote_soft"),
        default="publisher_binary",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite run: {args.output}")
    repository_root = Path(__file__).resolve().parents[1]
    resolved_output = args.output.resolve()
    if resolved_output == repository_root or repository_root in resolved_output.parents:
        raise ValueError("training artifacts must be written outside the repository")

    started_utc = datetime.now(UTC)
    started = time.perf_counter()
    metadata, arrays = _load_feature_cache(args.features)
    image_hashes = arrays["image-features:asset_sha256"]
    image_array = arrays["image-features:spatial_tokens"]
    question_array = arrays["question-features:cls_features"]
    train_rows = {
        key: arrays[f"train-rows:{key}"]
        for key in (
            "image_index",
            "question_index",
            "question_group_sha256",
            "crowd_unanswerable_votes",
            "crowd_status",
            "answer_type",
            "target",
        )
    }
    validation_rows = {
        key: arrays[f"validation-rows:{key}"] for key in train_rows
    }
    _validate_rows(train_rows, metadata["train_rows"])
    _validate_rows(validation_rows, metadata["validation_rows"])
    if set(train_rows["image_index"].tolist()) & set(validation_rows["image_index"].tolist()):
        raise ValueError("feature-cache image indices overlap across splits")
    if set(train_rows["question_group_sha256"].tolist()) & set(
        validation_rows["question_group_sha256"].tolist()
    ):
        raise ValueError("feature-cache question groups overlap across splits")
    if args.sampling_policy == "question_group_uniform" and args.modes != ["paired"]:
        raise ValueError("question-group weighting is a paired-mode-only comparison")
    if args.target_policy == "crowd_vote_soft" and args.modes != ["paired"]:
        raise ValueError("crowd_vote_soft is restricted to the paired-mode comparison")
    sample_weights = (
        equal_group_sample_weights(train_rows["question_group_sha256"])
        if args.sampling_policy == "question_group_uniform"
        else None
    )
    train_soft_targets = (
        soft_vote_targets(train_rows["crowd_unanswerable_votes"])
        if args.target_policy == "crowd_vote_soft"
        else None
    )

    args.output.mkdir(parents=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    image_features = torch.from_numpy(image_array.astype(np.float32)).to(device)
    question_features = torch.from_numpy(question_array.astype(np.float32)).to(device)
    variant_results = {}
    paired_model = None
    paired_gates = None
    for mode in args.modes:
        model, history, best_epoch, probabilities, gates = _train_mode(
            mode=mode,
            image_features=image_features,
            question_features=question_features,
            train_rows=train_rows,
            validation_rows=validation_rows,
            device=device,
            output=args.output,
            sample_weights=sample_weights,
            sampling_policy=args.sampling_policy,
            soft_targets=train_soft_targets,
        )
        _write_predictions(
            args.output / f"{mode}-validation-predictions.jsonl",
            probabilities,
            validation_rows,
            image_hashes,
            condition=mode,
            use_image=mode != "text_only",
        )
        variant_results[mode] = {
            "best_epoch": best_epoch,
            "best_checkpoint_sha256": _sha256_file(args.output / f"{mode}-best.pt"),
            "final_checkpoint_sha256": _sha256_file(args.output / f"{mode}-final.pt"),
            "validation": classification_metrics(probabilities, validation_rows["target"]),
            "validation_against_crowd_votes": crowd_vote_metrics(
                probabilities, validation_rows["crowd_unanswerable_votes"]
            ),
            "validation_by_crowd_status": _metrics_by_group(
                probabilities, validation_rows, "crowd_status", CROWD_STATUSES
            ),
            "validation_by_answer_type": _metrics_by_group(
                probabilities,
                validation_rows,
                "answer_type",
                {value: key for key, value in metadata["answer_type_ids"].items()},
            ),
            "history": history,
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
        }
        if mode == "paired":
            paired_model = model
            paired_gates = gates

    if paired_model is None or paired_gates is None:
        raise RuntimeError("paired model was not trained")
    matched_probabilities = np.asarray(
        [
            json.loads(line)["probabilities"]
            for line in (args.output / "paired-validation-predictions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ],
        dtype=np.float64,
    )
    paired_model.eval()
    zero_images = torch.zeros_like(image_features)
    zero_probabilities, _ = _evaluate(
        paired_model,
        mode="paired",
        image_features=zero_images,
        question_features=question_features,
        rows=validation_rows,
        device=device,
    )
    image_order = image_derangement(validation_rows["image_index"])
    shuffled_rows = dict(validation_rows)
    shuffled_rows["image_index"] = validation_rows["image_index"][image_order]
    shuffled_probabilities, _ = _evaluate(
        paired_model,
        mode="paired",
        image_features=image_features,
        question_features=question_features,
        rows=shuffled_rows,
        device=device,
    )
    _write_predictions(
        args.output / "paired-zero-image-predictions.jsonl",
        zero_probabilities,
        validation_rows,
        image_hashes,
        condition="paired_zero_image",
        use_image=False,
    )
    _write_predictions(
        args.output / "paired-shuffled-image-predictions.jsonl",
        shuffled_probabilities,
        shuffled_rows,
        image_hashes,
        condition="paired_shuffled_image",
    )
    matched_target = validation_rows["target"]
    groups = validation_rows["question_group_sha256"]
    prior = np.tile(
        [1.0 - float(train_rows["target"].mean()), float(train_rows["target"].mean())],
        (len(matched_target), 1),
    )
    controls = {
        "constant_train_prior": classification_metrics(prior, matched_target),
        "paired_matched": classification_metrics(matched_probabilities, matched_target),
        "paired_zero_image": classification_metrics(zero_probabilities, matched_target),
        "paired_shuffled_image": classification_metrics(shuffled_probabilities, matched_target),
        "paired_gate_mean": {
            "question": float(paired_gates[:, 0].mean()),
            "image": float(paired_gates[:, 1].mean()),
        },
        "paired_vs_zero_image_group_bootstrap": grouped_bootstrap_delta(
            matched_probabilities,
            zero_probabilities,
            matched_target,
            groups,
            seed=SEED,
        ),
        "paired_vs_shuffled_image_group_bootstrap": grouped_bootstrap_delta(
            matched_probabilities,
            shuffled_probabilities,
            matched_target,
            groups,
            seed=SEED,
        ),
        "shuffled_image_derangement": {
            "seed": 17017,
            "changed_rows": int(
                np.sum(
                    validation_rows["image_index"][image_order]
                    != validation_rows["image_index"]
                )
            ),
            "rows": len(image_order),
        },
    }
    unique_groups, group_inverse = np.unique(
        train_rows["question_group_sha256"], return_inverse=True
    )
    group_weight_totals = (
        np.bincount(group_inverse, weights=sample_weights)
        if sample_weights is not None
        else None
    )
    result = {
        "schema_version": 1,
        "status": "PASS_EXECUTION_ONLY",
        "experiment_id": "vizwiz-answerability-path-a-v0",
        "started_utc": started_utc.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
        "seed": SEED,
        "epochs_per_variant": EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "selector": "minimum internal-validation NLL for the requested evidence modes",
        "sampling_policy": args.sampling_policy,
        "target_policy": args.target_policy,
        "modes": args.modes,
        "sampling_accounting": {
            "question_groups": int(len(unique_groups)),
            "unique_rows_per_epoch": int(len(train_rows["target"])),
            "repeated_rows_per_epoch": 0,
            "per_example_weight_min": (
                float(sample_weights.min()) if sample_weights is not None else 1.0
            ),
            "per_example_weight_max": (
                float(sample_weights.max()) if sample_weights is not None else 1.0
            ),
            "total_weight": (
                float(sample_weights.sum())
                if sample_weights is not None
                else len(train_rows["target"])
            ),
            "per_group_total_weight_min": (
                float(group_weight_totals.min())
                if sample_weights is not None
                else None
            ),
            "per_group_total_weight_max": (
                float(group_weight_totals.max())
                if sample_weights is not None
                else None
            ),
        },
        "selection_uses_publisher_validation_or_test": False,
        "feature_metadata_sha256": _sha256_file(args.features / "feature-metadata.json"),
        "frozen_parameters": metadata["frozen_parameters"],
        "trainable_parameters": variant_results["paired"]["trainable_parameters"],
        "prequantized_total_parameters": sum(metadata["frozen_parameters"].values())
        + variant_results["paired"]["trainable_parameters"],
        "train_rows_consumed_per_variant": len(train_rows["target"]) * EPOCHS,
        "train_rows_consumed_total": len(train_rows["target"]) * EPOCHS * len(args.modes),
        "training_curves_are_in_sample": True,
        "internal_validation_is_blind": False,
        "variants": variant_results,
        "controls": controls,
        "cost_usd": 0,
        "exact_resume": False,
    }
    (args.output / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
