"""Compare independent Path A probes with a shared latent and task heads.

Only non-exposed, grouped training-derived validation rows are admitted. Public
evaluation rows are read only as ID/input exclusion keys; their labels are not
used. The frozen Japanese BERT emits cached CLS features on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from scripts.audit_jethics_public_exposure import normalize, read_csv
from scripts.fit_jcommonsense_frozen_bert import (
    EXPECTED_WEIGHT_SHA256,
    MODEL_REVISION,
    classification_report,
    extract_cls_features,
    fit_linear_probe,
)

SOURCE_REVISION = "6080b278738fef66ad94d3cd7fb53a78b1d5ac43"
EXPECTED_ROLE_SHA256 = "43a8f67119d6dbefd3aabb8cb2500fc2a3cb76bd87a96d6bf6017ec3a90b15b5"
EXPECTED_IMPARTIALITY_SHA256 = "eddaacf520760229ee879b28fd90a64040d6e6df6c0a126e3751141ca791bb38"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def prepare_task(rows: list[dict[str, str]], split: dict[str, Any], *, task: str) -> dict[str, Any]:
    train_ids = split["train_ids"]
    validation_ids = split["validation_ids"]
    train_group = split["train_group_by_id"]
    validation_group = split["validation_group_by_id"]
    allowed = set(train_ids) | set(validation_ids)
    row_by_id = {row[""]: row for row in rows}
    if len(row_by_id) != len(rows):
        raise ValueError(f"{task} row IDs are not unique")
    if not allowed <= set(row_by_id):
        raise ValueError(f"{task} split references unknown rows")
    if set(train_ids) & set(validation_ids):
        raise ValueError(f"{task} train/validation IDs overlap")

    def make(ids: list[str], group_by_id: dict[str, str]) -> dict[str, Any]:
        texts: list[str] = []
        labels: list[int] = []
        groups: list[str] = []
        for row_id in ids:
            row = row_by_id[row_id]
            if task == "deontology_role":
                text = f"役割: {row['role']} 義務: {row['duty']}"
            else:
                text = row["sentence"]
            texts.append(text)
            labels.append(int(row["label"]))
            groups.append(group_by_id[row_id])
        if set(labels) != {0, 1}:
            raise ValueError(f"{task} fold must contain both binary labels")
        return {"ids": ids, "texts": texts, "labels": labels, "groups": groups}

    return {
        "train": make(train_ids, train_group),
        "validation": make(validation_ids, validation_group),
    }


class SharedTaskHeads(nn.Module):
    def __init__(self, feature_size: int, hidden_size: int = 128) -> None:
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(feature_size, hidden_size), nn.GELU())
        self.heads = nn.ModuleDict(
            {
                "deontology_role": nn.Linear(hidden_size, 2),
                "justice_impartiality": nn.Linear(hidden_size, 2),
            }
        )

    def forward(self, task: str, features: Tensor) -> Tensor:
        return self.heads[task](self.shared(features))


def group_bootstrap_delta(
    prediction: Tensor,
    baseline: Tensor,
    labels: Tensor,
    groups: list[str],
    *,
    seed: int = 17012026,
    replicates: int = 2000,
) -> dict[str, Any]:
    by_group: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        by_group.setdefault(group, []).append(index)
    ordered = sorted(by_group)
    generator = random.Random(seed)
    deltas: dict[str, list[float]] = {"accuracy": [], "nll": [], "brier": []}
    target = labels.tolist()
    for _ in range(replicates):
        sampled = [generator.choice(ordered) for _ in ordered]
        indices = [i for group in sampled for i in by_group[group]]
        y = labels[indices]
        for metric, metric_fn in (
            ("accuracy", lambda logits, t: float((logits.argmax(-1) == t).float().mean())),
            ("nll", lambda logits, t: float(F.cross_entropy(logits, t))),
            (
                "brier",
                lambda logits, t: float(
                    (torch.softmax(logits, -1) - F.one_hot(t, 2).float()).square().sum(-1).mean()
                ),
            ),
        ):
            deltas[metric].append(
                metric_fn(prediction[indices], y) - metric_fn(baseline[indices], y)
            )
    del target
    return {
        "unit": "validation group",
        "seed": seed,
        "replicates": replicates,
        "delta_definition": "shared-task-head minus independent linear probe",
        "delta_ci95": {
            key: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            for key, values in deltas.items()
        },
    }


def load_model(path: Path) -> tuple[int, dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, use_fast=False, trust_remote_code=False
    )
    model = (
        AutoModel.from_pretrained(
            path, local_files_only=True, add_pooling_layer=False, trust_remote_code=False
        )
        .to("cpu")
        .eval()
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    weight_files = list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin"))
    if not weight_files or not any(digest(item) == EXPECTED_WEIGHT_SHA256 for item in weight_files):
        raise ValueError("local Japanese-BERT checkpoint does not match the audited weight hash")
    del tokenizer, model
    return len(weight_files), {"weight_file_names": [item.name for item in weight_files]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--exclusion-dir", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()

    role_path = args.candidate_dir / "role.csv"
    impartiality_path = args.candidate_dir / "impartiality.csv"
    if (
        digest(role_path) != EXPECTED_ROLE_SHA256
        or digest(impartiality_path) != EXPECTED_IMPARTIALITY_SHA256
    ):
        raise ValueError("candidate pool hashes do not match the pinned JETHICS archive")
    split = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    if split["source_revision"] != SOURCE_REVISION:
        raise ValueError("split manifest source revision mismatch")
    role = prepare_task(read_csv(role_path), split["role"], task="deontology_role")
    impartiality = prepare_task(
        read_csv(impartiality_path), split["impartiality"], task="justice_impartiality"
    )
    exclusion_checks: dict[str, Any] = {}
    for task in ("role", "impartiality"):
        exposed = read_csv(args.exclusion_dir / f"{task}_test1000.csv") + read_csv(
            args.exclusion_dir / f"{task}_train8.csv"
        )
        ids = {row[""] for row in exposed}
        admitted = set(split[task]["train_ids"]) | set(split[task]["validation_ids"])
        if ids & admitted:
            raise ValueError(f"{task} public sample ID leaked into development split")
        if task == "role":
            groups = {normalize(row["role"]) for row in exposed}
            row_by_id = {row[""]: row for row in read_csv(role_path)}
            if groups & {normalize(row_by_id[item]["role"]) for item in admitted}:
                raise ValueError("publicly exposed role group leaked into development split")
        exclusion_checks[task] = {"public_ids_excluded": len(ids), "id_overlap": 0}

    task_data = {"deontology_role": role, "justice_impartiality": impartiality}
    all_texts: list[str] = []
    offsets: dict[str, dict[str, tuple[int, int]]] = {}
    for task_name, task in task_data.items():
        offsets[task_name] = {}
        for fold in ("train", "validation"):
            start = len(all_texts)
            all_texts.extend(task[fold]["texts"])
            offsets[task_name][fold] = (start, len(all_texts))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.output_dir.joinpath("effective-config.json").write_text(
        json.dumps(
            {
                "source_revision": SOURCE_REVISION,
                "role_sha256": digest(role_path),
                "impartiality_sha256": digest(impartiality_path),
                "split_manifest_sha256": digest(args.split_manifest),
                "model_id": "tohoku-nlp/bert-base-japanese-v3",
                "model_revision": MODEL_REVISION,
                "model_weight_sha256": EXPECTED_WEIGHT_SHA256,
                "feature": "frozen final-layer CLS, max length 128",
                "architectures": [
                    "independent linear probe per task",
                    "shared 128 GELU latent + task heads",
                ],
                "shared_head_training": {
                    "seed": 17,
                    "epochs": 200,
                    "optimizer": "AdamW",
                    "learning_rate": 0.001,
                    "weight_decay": 0.0001,
                    "dropout": 0.0,
                    "task_losses": "equal mean of task-specific binary cross entropy",
                    "selection": "minimum mean validation NLL across the two tasks",
                },
                "development_exposure": "grouped validation from official training rows; not blind",
                "public_samples": (
                    "ID/input fields used only as exclusions; labels and scores not used"
                ),
                "exclusion_checks": exclusion_checks,
                "seed": 17,
                "device": "cpu",
                "cpu_threads": args.cpu_threads,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(17)
    np.random.seed(17)
    start_time = time.perf_counter()
    _, local_model_file_info = load_model(args.model_dir)
    features, feature_info = extract_cls_features(
        all_texts,
        model_dir=args.model_dir,
        batch_size=32,
        max_length=128,
        cpu_threads=args.cpu_threads,
    )
    feature_seconds = time.perf_counter() - start_time
    np.savez_compressed(
        args.output_dir / "frozen-features.npz",
        features=features.numpy(),
        offsets=np.asarray(
            [offsets[t][f] for t in task_data for f in ("train", "validation")], dtype=np.int64
        ),
    )
    feature_file_sha256 = digest(args.output_dir / "frozen-features.npz")

    index_sets: dict[str, dict[str, Tensor]] = {}
    labels: dict[str, dict[str, Tensor]] = {}
    reports: dict[str, dict[str, Any]] = {}
    independent_logits: dict[str, dict[str, Tensor]] = {}
    fit_start = time.perf_counter()
    for task_name, task in task_data.items():
        index_sets[task_name] = {}
        labels[task_name] = {}
        independent_logits[task_name] = {}
        x_train_start, x_train_end = offsets[task_name]["train"]
        x_val_start, x_val_end = offsets[task_name]["validation"]
        x_train = features[x_train_start:x_train_end]
        y_train = torch.tensor(task["train"]["labels"], dtype=torch.long)
        x_validation = features[x_val_start:x_val_end]
        y_validation = torch.tensor(task["validation"]["labels"], dtype=torch.long)
        head, train_loss, closure_calls = fit_linear_probe(
            x_train, y_train, seed=17, l2_weight=1e-4, max_iter=100
        )
        with torch.no_grad():
            train_logits = head(x_train).clone()
            validation_logits = head(x_validation).clone()
        independent_logits[task_name] = {"train": train_logits, "validation": validation_logits}
        reports[task_name] = {
            "independent_linear": {
                "train": classification_report(train_logits, y_train),
                "validation": classification_report(validation_logits, y_validation),
                "train_loss": train_loss,
                "lbfgs_closure_calls": closure_calls,
                "trainable_parameters": sum(parameter.numel() for parameter in head.parameters()),
            }
        }
        save_file(
            {
                f"{task_name}.{key}": value.detach().cpu().contiguous()
                for key, value in head.state_dict().items()
            },
            str(args.output_dir / f"{task_name}-linear.safetensors"),
        )
        index_sets[task_name] = {
            "train": torch.arange(x_train_start, x_train_end),
            "validation": torch.arange(x_val_start, x_val_end),
        }
        labels[task_name] = {"train": y_train, "validation": y_validation}

    shared = SharedTaskHeads(features.shape[1])
    optimizer = torch.optim.AdamW(shared.parameters(), lr=0.001, weight_decay=0.0001)
    history: list[dict[str, Any]] = []
    best_nll = float("inf")
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    for epoch in range(1, 201):
        shared.train()
        optimizer.zero_grad(set_to_none=True)
        losses: list[Tensor] = []
        for task_name in task_data:
            idx = index_sets[task_name]["train"]
            losses.append(
                F.cross_entropy(shared(task_name, features[idx]), labels[task_name]["train"])
            )
        loss = torch.stack(losses).mean()
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(shared.parameters(), 1.0))
        if not torch.isfinite(loss) or not torch.isfinite(torch.tensor(grad_norm)):
            raise FloatingPointError("shared multi-task readout produced non-finite loss/gradient")
        optimizer.step()
        shared.eval()
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss_macro": float(loss),
            "gradient_norm": grad_norm,
        }
        val_nll: list[float] = []
        with torch.no_grad():
            for task_name in task_data:
                train_logits = shared(task_name, features[index_sets[task_name]["train"]]).clone()
                val_logits = shared(
                    task_name, features[index_sets[task_name]["validation"]]
                ).clone()
                train_metrics = classification_report(train_logits, labels[task_name]["train"])
                val_metrics = classification_report(val_logits, labels[task_name]["validation"])
                row[f"{task_name}_train"] = train_metrics
                row[f"{task_name}_validation"] = val_metrics
                val_nll.append(val_metrics["nll"])
            row["validation_macro_nll"] = sum(val_nll) / len(val_nll)
        history.append(row)
        if row["validation_macro_nll"] < best_nll:
            best_nll = row["validation_macro_nll"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in shared.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("no finite shared-task checkpoint was selected")
    shared.load_state_dict(best_state)
    shared.eval()
    shared_reports: dict[str, Any] = {}
    val_group_bootstrap: dict[str, Any] = {}
    predictions: list[dict[str, Any]] = []
    for task_name, task in task_data.items():
        with torch.no_grad():
            train_logits = shared(task_name, features[index_sets[task_name]["train"]]).clone()
            val_logits = shared(task_name, features[index_sets[task_name]["validation"]]).clone()
        y_train, y_val = labels[task_name]["train"], labels[task_name]["validation"]
        shared_reports[task_name] = {
            "train": classification_report(train_logits, y_train),
            "validation": classification_report(val_logits, y_val),
        }
        val_group_bootstrap[task_name] = group_bootstrap_delta(
            val_logits,
            independent_logits[task_name]["validation"],
            y_val,
            task["validation"]["groups"],
        )
        probs = torch.softmax(val_logits, -1).tolist()
        for row_id, target, probability in zip(
            task["validation"]["ids"], y_val.tolist(), probs, strict=True
        ):
            predictions.append(
                {
                    "task": task_name,
                    "id": row_id,
                    "target": target,
                    "prediction": int(max(range(2), key=probability.__getitem__)),
                    "probabilities": probability,
                }
            )
    trainable_count = sum(parameter.numel() for parameter in shared.parameters())
    save_file(
        {key: value.detach().cpu().contiguous() for key, value in best_state.items()},
        str(args.output_dir / "best-shared-task-heads.safetensors"),
    )
    saved_path = args.output_dir / "best-shared-task-heads.safetensors"
    reloaded = SharedTaskHeads(features.shape[1]).eval()
    reloaded.load_state_dict(load_file(str(saved_path), device="cpu"))
    with torch.no_grad():
        reload_parity = all(
            torch.equal(
                shared(task_name, features[index_sets[task_name]["validation"]]),
                reloaded(task_name, features[index_sets[task_name]["validation"]]),
            )
            for task_name in task_data
        )
    if not reload_parity:
        raise RuntimeError("shared task-head checkpoint reload changed validation logits")
    (args.output_dir / "training-history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "validation-predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions),
        encoding="utf-8",
    )
    metrics = {
        "status": "COMPLETED",
        "selected_epoch": best_epoch,
        "selected_validation_macro_nll": best_nll,
        "independent_linear": {task: reports[task]["independent_linear"] for task in task_data},
        "shared_task_heads": shared_reports,
        "group_bootstrap_delta": val_group_bootstrap,
        "shared_head_trainable_parameters": trainable_count,
        "independent_heads_trainable_parameters_total": 4 * features.shape[1] + 4,
        "frozen_encoder_parameters": 110616576,
        "total_parameters_before_quantization": 110616576 + trainable_count,
        "selection_rule": "minimum mean validation NLL across two tasks over 200 fixed epochs",
        "validation_is_development_data": True,
        "save_reload_validation_logits_exact": reload_parity,
        "public_evaluation_sample_metrics_used": False,
        "timing_seconds": {
            "features": feature_seconds,
            "readouts_and_curves": time.perf_counter() - fit_start,
            "total": time.perf_counter() - start_time,
        },
        "feature_extraction": feature_info,
        "local_model_files": local_model_file_info,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "cpu_threads": args.cpu_threads,
        },
        "hashes": {
            "effective_config_sha256": digest(args.output_dir / "effective-config.json"),
            "features_sha256": feature_file_sha256,
            "shared_head_sha256": digest(args.output_dir / "best-shared-task-heads.safetensors"),
            "predictions_sha256": digest(args.output_dir / "validation-predictions.jsonl"),
            "training_history_sha256": digest(args.output_dir / "training-history.json"),
        },
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
