"""Run a frozen Japanese-BERT CLS + linear Decision probe on a fixed split.

The encoder executes on CPU in this runner to avoid competing with unrelated
live GPU work. The official JCommonsenseMorality dev/test files are never read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer

from scripts.audit_jcommonsense_morality_data import Example, load_split, sha256
from tiny_omni_decision.decision_math import (
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
)

MODEL_REVISION = "65243d6e5629b969c77309f217bd7b1a79d43c7e"
EXPECTED_WEIGHT_SHA256 = "e172862e0674054d65e0ba40d67df2a4687982f589db44aa27091c386e5450a4"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_fixed_split(train_path: Path, split_path: Path) -> tuple[list[Example], dict[str, Any]]:
    examples = load_split(train_path)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split.get("source_train_sha256") != sha256(train_path):
        raise ValueError("split manifest source hash does not match train CSV")
    train_ids, validation_ids = split["train_indices"], split["validation_indices"]
    if len(set(train_ids + validation_ids)) != len(examples):
        raise ValueError("split indices do not partition the train CSV")
    if set(train_ids) & set(validation_ids):
        raise ValueError("split indices overlap")
    if sorted(train_ids + validation_ids) != list(range(len(examples))):
        raise ValueError("split indices are not a complete row partition")
    return examples, split


def extract_cls_features(
    texts: list[str], *, model_dir: Path, batch_size: int, max_length: int, cpu_threads: int
) -> tuple[Tensor, dict[str, Any]]:
    torch.set_num_threads(cpu_threads)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, use_fast=False, trust_remote_code=False
    )
    model = AutoModel.from_pretrained(
        model_dir,
        local_files_only=True,
        add_pooling_layer=False,
        trust_remote_code=False,
    ).to("cpu").eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("encoder parameters are not fully frozen")
    if max_length > int(model.config.max_position_embeddings):
        raise ValueError("max_length exceeds the encoder positional embedding limit")

    encoded_lengths = [
        len(tokenizer.encode(text, add_special_tokens=True, truncation=False)) for text in texts
    ]
    truncated_count = sum(length > max_length for length in encoded_lengths)
    feature_batches: list[Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            hidden = model(**batch).last_hidden_state
            cls = hidden[:, 0, :].to(dtype=torch.float32, device="cpu")
            if not torch.isfinite(cls).all():
                raise FloatingPointError("encoder emitted a non-finite CLS feature")
            feature_batches.append(cls.contiguous())
    # Clone outside inference_mode so autograd can save feature inputs while
    # fitting the linear head (only the head itself receives gradients).
    features = torch.cat(feature_batches, dim=0).clone()
    return features, {
        "encoder_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "hidden_size": int(model.config.hidden_size),
        "encoder_frozen": all(not parameter.requires_grad for parameter in model.parameters()),
        "feature_pooling": "last_hidden_state CLS token",
        "truncated_examples_at_max_length": truncated_count,
        "max_length": max_length,
        "batch_size": batch_size,
        "device": "cpu",
        "tokenizer_class": tokenizer.__class__.__name__,
    }


def fit_linear_probe(
    train_features: Tensor,
    train_labels: Tensor,
    *,
    seed: int,
    l2_weight: float,
    max_iter: int,
) -> tuple[nn.Linear, float, int]:
    torch.manual_seed(seed)
    head = nn.Linear(train_features.shape[1], 2, dtype=torch.float32, device="cpu")
    optimizer = torch.optim.LBFGS(
        head.parameters(),
        lr=1.0,
        max_iter=max_iter,
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-8,
        tolerance_change=1e-10,
    )
    closure_calls = 0

    def closure() -> Tensor:
        nonlocal closure_calls
        closure_calls += 1
        optimizer.zero_grad(set_to_none=True)
        logits = head(train_features)
        loss = F.cross_entropy(logits, train_labels)
        loss = loss + 0.5 * l2_weight * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        final_loss = float(
            F.cross_entropy(head(train_features), train_labels)
            + 0.5 * l2_weight * head.weight.square().sum()
        )
    return head.eval(), final_loss, closure_calls


def classification_report(logits: Tensor, labels: Tensor) -> dict[str, Any]:
    probabilities = torch.softmax(logits, dim=-1).detach().cpu().tolist()
    targets = labels.detach().cpu().tolist()
    predictions = [max(range(2), key=row.__getitem__) for row in probabilities]
    class_counts = {label: targets.count(label) for label in (0, 1)}
    class_recall = {
        str(label): (
            sum(pred == target == label for pred, target in zip(predictions, targets, strict=True))
            / class_counts[label]
            if class_counts[label]
            else None
        )
        for label in (0, 1)
    }
    return {
        "count": len(targets),
        "accuracy": sum(
            pred == target for pred, target in zip(predictions, targets, strict=True)
        )
        / len(targets),
        "macro_accuracy": sum(value for value in class_recall.values() if value is not None)
        / sum(value is not None for value in class_recall.values()),
        "nll": negative_log_likelihood(probabilities, targets),
        "brier": brier_score(probabilities, targets),
        "ece_15": expected_calibration_error(probabilities, targets, 15),
        "mean_confidence": sum(max(row) for row in probabilities) / len(probabilities),
        "label_counts": {str(key): value for key, value in class_counts.items()},
        "recall_by_label_0_permissible_1_wrong": class_recall,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    start_time = time.perf_counter()
    if not args.smoke_rows and args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing experiment output: {args.output}")
    model_dir = args.model_dir.resolve()
    weight_path = model_dir / "pytorch_model.bin"
    weight_hash = sha256(weight_path)
    if weight_hash != EXPECTED_WEIGHT_SHA256:
        raise ValueError("local model weights do not match the pinned Tohoku revision")
    tokenizer_hashes = {
        name: sha256(model_dir / name)
        for name in ("vocab.txt", "tokenizer_config.json", "config.json", "README.md")
    }
    if args.smoke_rows:
        examples = load_split(args.train)[: args.smoke_rows]
        if not examples:
            raise ValueError("smoke selection is empty")
        examples = examples[: min(len(examples), args.smoke_rows)]
        split = None
    else:
        examples, split = load_fixed_split(args.train, args.split)

    encode_start = time.perf_counter()
    features, encoder_metadata = extract_cls_features(
        [row["text"] for row in examples],
        model_dir=model_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        cpu_threads=args.cpu_threads,
    )
    encode_seconds = time.perf_counter() - encode_start
    if args.smoke_rows:
        return {
            "status": "CPU_MODEL_TOKENIZER_FEATURE_SMOKE_PASS",
            "model_revision": MODEL_REVISION,
            "weight_sha256": weight_hash,
            "tokenizer_hashes": tokenizer_hashes,
            "rows_encoded": len(examples),
            "feature_shape": list(features.shape),
            "feature_all_finite": bool(torch.isfinite(features).all()),
            "encoder": encoder_metadata,
            "encode_seconds": encode_seconds,
            "smoke_only": True,
        }

    if split is None:
        raise AssertionError("full run requires a fixed split")
    train_indices = split["train_indices"]
    validation_indices = split["validation_indices"]
    labels = torch.tensor([row["label"] for row in examples], dtype=torch.long)
    train_x, train_y = features[train_indices], labels[train_indices]
    validation_x, validation_y = features[validation_indices], labels[validation_indices]
    fit_start = time.perf_counter()
    head, objective, closure_calls = fit_linear_probe(
        train_x,
        train_y,
        seed=args.seed,
        l2_weight=args.l2_weight,
        max_iter=args.max_iter,
    )
    fit_seconds = time.perf_counter() - fit_start
    with torch.inference_mode():
        train_logits = head(train_x)
        validation_logits = head(validation_x)
    train_report = classification_report(train_logits, train_y)
    validation_report = classification_report(validation_logits, validation_y)

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    feature_path = output_dir / "frozen_cls_features.npy"
    np.save(feature_path, features.numpy(), allow_pickle=False)
    feature_hash = sha256(feature_path)
    head_path = output_dir / "decision_head.safetensors"
    save_file(
        {name: tensor.detach().cpu().contiguous() for name, tensor in head.state_dict().items()},
        str(head_path),
    )
    reloaded_state = load_file(str(head_path), device="cpu")
    reloaded_head = nn.Linear(features.shape[1], 2, dtype=torch.float32, device="cpu").eval()
    reloaded_head.load_state_dict(reloaded_state, strict=True)
    with torch.inference_mode():
        reload_logits = reloaded_head(validation_x)
    reload_exact = torch.equal(validation_logits, reload_logits)
    if not reload_exact:
        raise RuntimeError("save/reload changed validation logits")

    prediction_path = output_dir / "validation-predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8", newline="\n") as stream:
        probabilities = torch.softmax(validation_logits, dim=-1).tolist()
        for row_index, target, row_probs in zip(
            validation_indices, validation_y.tolist(), probabilities, strict=True
        ):
            prediction = max(range(2), key=row_probs.__getitem__)
            stream.write(
                json.dumps(
                    {
                        "source_row_index": row_index,
                        "target": target,
                        "prediction": prediction,
                        "probabilities_class_0_permissible_then_1_wrong": row_probs,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )

    return {
        "status": "COMPLETED",
        "model": {
            "id": "tohoku-nlp/bert-base-japanese-v3",
            "revision": MODEL_REVISION,
            "license": "Apache-2.0",
            "weight_sha256": weight_hash,
            "weight_bytes": weight_path.stat().st_size,
            "tokenizer_hashes": tokenizer_hashes,
            **encoder_metadata,
        },
        "data": {
            "source_train_sha256": sha256(args.train),
            "split_manifest_sha256": sha256(args.split),
            "train_index_sha256": split["train_index_sha256"],
            "validation_index_sha256": split["validation_index_sha256"],
            "official_dev_used": False,
            "official_test_used": False,
            "train_count": len(train_indices),
            "validation_count": len(validation_indices),
        },
        "training": {
            "seed": args.seed,
            "head": "single linear layer, 768 -> 2",
            "head_trainable_parameters": sum(p.numel() for p in head.parameters()),
            "total_resident_parameters_before_quantization": encoder_metadata[
                "encoder_parameter_count"
            ]
            + sum(p.numel() for p in head.parameters()),
            "optimizer": "full-batch LBFGS, strong_wolfe",
            "max_iter": args.max_iter,
            "closure_calls": closure_calls,
            "l2_weight": args.l2_weight,
            "final_regularized_train_objective": objective,
            "best_checkpoint_selection": "not applicable; one deterministic converged linear probe",
        },
        "metrics": {"train": train_report, "validation": validation_report},
        "timing_seconds": {
            "feature_extraction": encode_seconds,
            "linear_probe_fit": fit_seconds,
            "total": time.perf_counter() - start_time,
        },
        "reload": {
            "checkpoint_sha256": sha256(head_path),
            "validation_logits_exact_after_reload": reload_exact,
        },
        "artifacts": {
            "features_file": feature_path.name,
            "features_sha256": feature_hash,
            "decision_head_file": head_path.name,
            "validation_predictions_file": prediction_path.name,
            "validation_predictions_sha256": sha256(prediction_path),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "cpu_threads": args.cpu_threads,
            "cuda_used": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--l2-weight", type=float, default=0.0001)
    parser.add_argument("--smoke-rows", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 4 or args.cpu_threads < 1:
        raise ValueError("batch-size, max-length and cpu-threads must be positive")
    if args.max_iter < 1 or args.l2_weight < 0 or args.smoke_rows < 0:
        raise ValueError("max-iter must be positive; l2-weight and smoke-rows nonnegative")
    report = run(args)
    args.output.mkdir(parents=True, exist_ok=True) if args.smoke_rows else None
    output_file = args.output / ("smoke-report.json" if args.smoke_rows else "run-metadata.json")
    output_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
