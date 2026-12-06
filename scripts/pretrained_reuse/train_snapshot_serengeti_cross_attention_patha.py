"""Fit controlled frozen-feature Snapshot Decision readout comparisons."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from scripts.pretrained_reuse.snapshot_serengeti_cross_attention_model import (
    SnapshotCrossAttentionDecision,
    trainable_parameter_count,
)

COHORT_SHA256 = "b82c49ba9027fefa6118f3c63c35793ada36bb84745067bc0d5f1ab2dd806e3f"
TEXT_REVISION = "4ca70771034acceecb2e72475f72050fcdde4ddc"
TEXT_WEIGHT_SHA256 = "cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433"
TEXT_MODEL_DIR = Path(
    r"C:\Users\junny\.cache\huggingface\hub\models--sentence-transformers--paraphrase-MiniLM-L3-v2"
    r"\snapshots\4ca70771034acceecb2e72475f72050fcdde4ddc"
)
SPECIES_NAMES = {
    "wildebeest": "wildebeest",
    "zebra": "zebra",
    "gazellethomsons": "Thomson's gazelle",
    "buffalo": "African buffalo",
    "elephant": "elephant",
    "impala": "impala",
    "giraffe": "giraffe",
    "gazellegrants": "Grant's gazelle",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_cohort_hash(path: Path, expected_sha256: str) -> str:
    """Verify that a run is pinned to its declared immutable cohort."""
    normalized = expected_sha256.casefold()
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise ValueError("expected cohort SHA-256 must contain exactly 64 hex characters")
    actual = sha256_file(path)
    if actual != normalized:
        raise ValueError("frozen cohort hash mismatch")
    return actual


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def candidate_prompt(task: str, species: str, option: str) -> str:
    species_name = SPECIES_NAMES.get(species)
    if species_name is None:
        raise ValueError(f"species has no frozen English name mapping: {species}")
    if task == "presence":
        question = f"Is a {species_name} visible in these camera-trap images?"
    elif task == "count":
        question = f"How many {species_name} are visible in these camera-trap images?"
    else:
        raise ValueError(f"unsupported task: {task}")
    return f"Question: {question} Candidate answer: {option}."


def option_bank(device: torch.device) -> tuple[dict[tuple[str, str, str], torch.Tensor], int]:
    from transformers import AutoModel, AutoTokenizer

    weight_path = TEXT_MODEL_DIR / "model.safetensors"
    if sha256_file(weight_path) != TEXT_WEIGHT_SHA256:
        raise ValueError("pinned MiniLM weight hash mismatch")
    tokenizer = AutoTokenizer.from_pretrained(
        TEXT_MODEL_DIR, local_files_only=True, trust_remote_code=False
    )
    encoder = (
        AutoModel.from_pretrained(TEXT_MODEL_DIR, local_files_only=True, trust_remote_code=False)
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    prompts = {
        (task, species, option): candidate_prompt(task, species, option)
        for task in ("presence", "count")
        for species in SPECIES_NAMES
        for option in (
            ("no", "yes")
            if task == "presence"
            else ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11-50", "51+")
        )
    }
    keys = list(prompts)
    tokens = tokenizer(
        [prompts[key] for key in keys],
        max_length=64,
        truncation=True,
        padding=True,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        hidden = encoder(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).float().cpu()
    if pooled.shape != (len(keys), 384) or not torch.isfinite(pooled).all():
        raise ValueError("MiniLM option embeddings have invalid shape or values")
    bank = {key: value for key, value in zip(keys, pooled, strict=True)}
    del encoder
    return bank, len(keys)


def read_features(
    feature_dir: Path,
    cohort: dict[str, Any],
    *,
    allow_smoke: bool = False,
    expected_cohort_sha256: str = COHORT_SHA256,
) -> dict[str, np.ndarray]:
    manifest_path = feature_dir / "feature-extraction-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    allowed_statuses = {"FEATURE_EXTRACTION_COMPLETE"}
    if allow_smoke:
        allowed_statuses.add("SMOKE_ONLY")
    if (
        manifest.get("status") not in allowed_statuses
        or manifest.get("cohort_sha256") != expected_cohort_sha256.casefold()
        or manifest.get("model_weight_sha256")
        != "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
    ):
        raise ValueError("feature extraction is incomplete or differs from frozen inputs")
    expected_count = sum(
        cohort["folds"][fold]["unique_event_count"] for fold in ("fit", "development")
    )
    if (
        manifest["status"] == "FEATURE_EXTRACTION_COMPLETE"
        and manifest["selected_events"] != expected_count
    ):
        raise ValueError("feature manifest event count differs from frozen cohort")
    event_fold = {
        row["event_id"]: fold
        for fold in ("fit", "development")
        for row in cohort["folds"][fold]["queries"]
    }
    features: dict[str, np.ndarray] = {}
    for record in manifest["feature_records"]:
        event_id = record["event_id"]
        fold = event_fold.get(event_id)
        if fold is None:
            raise ValueError(f"feature event is absent from frozen cohort: {event_id}")
        path = feature_dir / fold / record["feature_file"]
        if sha256_file(path) != record["feature_sha256"]:
            raise ValueError(f"feature hash mismatch: {path.name}")
        value = np.load(path, allow_pickle=False)
        if value.shape != (257, 384) or value.dtype != np.float16 or not np.isfinite(value).all():
            raise ValueError(f"invalid frozen event feature: {path.name}")
        if record["event_id"] in features:
            raise ValueError(f"duplicate event features: {record['event_id']}")
        features[record["event_id"]] = value
    return features


def task_rows(cohort: dict[str, Any], fold: str, task: str) -> list[dict[str, Any]]:
    rows = [row for row in cohort["folds"][fold]["queries"] if row["task"] == task]
    for row in rows:
        if row["target"] not in row["options"]:
            raise ValueError(f"target absent from supplied options: {row['query_id']}")
    return rows


def batch_inputs(
    rows: list[dict[str, Any]],
    indices: list[int],
    features: dict[str, np.ndarray],
    bank: dict[tuple[str, str, str], torch.Tensor],
    task: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image = torch.from_numpy(
        np.stack([features[rows[index]["event_id"]] for index in indices]).astype(np.float32)
    ).to(device)
    options = torch.stack(
        [
            torch.stack(
                [bank[(task, rows[index]["species"], option)] for option in rows[index]["options"]]
            )
            for index in indices
        ]
    ).to(device)
    targets = torch.tensor(
        [rows[index]["options"].index(rows[index]["target"]) for index in indices],
        dtype=torch.long,
        device=device,
    )
    return image, options, targets


def prediction_metrics(rows: list[dict[str, Any]], probabilities: np.ndarray) -> dict[str, Any]:
    targets = np.asarray([row["options"].index(row["target"]) for row in rows], dtype=np.int64)
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == targets
    nll = -np.log(np.maximum(probabilities[np.arange(len(rows)), targets], 1e-12))
    one_hot = np.eye(probabilities.shape[1], dtype=np.float64)[targets]
    brier = np.square(probabilities - one_hot).sum(axis=1)

    def ece(mask: np.ndarray | None = None) -> float:
        chosen = np.ones(len(rows), dtype=bool) if mask is None else mask
        chosen_count = int(chosen.sum())
        result = 0.0
        for lower in np.linspace(0, 1, 16)[:-1]:
            upper = lower + 1 / 15
            bins = (
                chosen
                & (confidence >= lower)
                & ((confidence < upper) if upper < 1 else (confidence <= upper))
            )
            if bins.any():
                result += (bins.sum() / chosen_count) * abs(
                    float(correct[bins].mean() - confidence[bins].mean())
                )
        return result

    by_species = {}
    for species in sorted({row["species"] for row in rows}):
        mask = np.asarray([row["species"] == species for row in rows])
        by_species[species] = {
            "count": int(mask.sum()),
            "accuracy": float(correct[mask].mean()),
            "nll": float(nll[mask].mean()),
            "brier": float(brier[mask].mean()),
            "ece": ece(mask),
        }
    return {
        "count": len(rows),
        "accuracy": float(correct.mean()),
        "nll": float(nll.mean()),
        "brier": float(brier.mean()),
        "ece": ece(),
        "macro_species_accuracy": float(np.mean([v["accuracy"] for v in by_species.values()])),
        "macro_species_nll": float(np.mean([v["nll"] for v in by_species.values()])),
        "macro_species_brier": float(np.mean([v["brier"] for v in by_species.values()])),
        "macro_species_ece": float(np.mean([v["ece"] for v in by_species.values()])),
        "by_species": by_species,
    }


def shared_gradient_cosine(
    loss_a: torch.Tensor, loss_b: torch.Tensor, parameters: list[torch.nn.Parameter]
) -> float | None:
    gradients_a = torch.autograd.grad(loss_a, parameters, retain_graph=True, allow_unused=True)
    gradients_b = torch.autograd.grad(loss_b, parameters, retain_graph=True, allow_unused=True)
    flat_a = torch.cat([grad.reshape(-1) for grad in gradients_a if grad is not None])
    flat_b = torch.cat([grad.reshape(-1) for grad in gradients_b if grad is not None])
    norm = flat_a.norm() * flat_b.norm()
    if not torch.isfinite(norm) or norm.item() == 0:
        return None
    return float(torch.dot(flat_a, flat_b).div(norm).detach().cpu())


def paired_site_bootstrap(
    rows: list[dict[str, Any]],
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    *,
    seed: int = 17,
    repetitions: int = 2000,
) -> dict[str, Any]:
    if len(rows) != len(probabilities_a) or len(rows) != len(probabilities_b):
        raise ValueError("paired bootstrap inputs have different row counts")
    sites = sorted({row["site_id"] for row in rows})
    if len(sites) < 2 or repetitions < 1:
        raise ValueError("paired bootstrap needs at least two sites and one repetition")
    indices_by_site = {
        site: np.asarray([i for i, row in enumerate(rows) if row["site_id"] == site])
        for site in sites
    }
    targets = np.asarray([row["options"].index(row["target"]) for row in rows])
    correct_a = probabilities_a.argmax(axis=1) == targets
    correct_b = probabilities_b.argmax(axis=1) == targets
    nll_a = -np.log(np.maximum(probabilities_a[np.arange(len(rows)), targets], 1e-12))
    nll_b = -np.log(np.maximum(probabilities_b[np.arange(len(rows)), targets], 1e-12))
    rng = np.random.default_rng(seed)
    accuracy_deltas = []
    nll_deltas = []
    for _ in range(repetitions):
        sampled_sites = rng.choice(sites, size=len(sites), replace=True)
        sample_indices = np.concatenate([indices_by_site[site] for site in sampled_sites])
        accuracy_deltas.append(
            float(correct_b[sample_indices].mean() - correct_a[sample_indices].mean())
        )
        nll_deltas.append(float(nll_b[sample_indices].mean() - nll_a[sample_indices].mean()))
    return {
        "cluster": "capture site",
        "site_count": len(sites),
        "repetitions": repetitions,
        "seed": seed,
        "delta_direction": "condition_b_minus_condition_a",
        "accuracy_delta_percentile_95": np.quantile(accuracy_deltas, [0.025, 0.975]).tolist(),
        "nll_delta_percentile_95": np.quantile(nll_deltas, [0.025, 0.975]).tolist(),
        "accuracy_delta_mean": float(np.mean(accuracy_deltas)),
        "nll_delta_mean": float(np.mean(nll_deltas)),
        "selection_split_used_for_model_selection": True,
    }


@torch.inference_mode()
def evaluate(
    model: SnapshotCrossAttentionDecision,
    rows: list[dict[str, Any]],
    features: dict[str, np.ndarray],
    bank: dict[tuple[str, str, str], torch.Tensor],
    task: str,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    predictions = []
    for start in range(0, len(rows), batch_size):
        indices = list(range(start, min(start + batch_size, len(rows))))
        image, options, _ = batch_inputs(rows, indices, features, bank, task, device)
        predictions.append(model(image, options, task=task).softmax(-1).cpu().numpy())
    return np.concatenate(predictions, axis=0)


def train_arm(
    arm: str,
    fit: dict[str, list[dict[str, Any]]],
    development: dict[str, list[dict[str, Any]]],
    features: dict[str, np.ndarray],
    bank: dict[tuple[str, str, str], torch.Tensor],
    output: Path,
    device: torch.device,
    *,
    epochs: int,
    smoke: bool,
) -> dict[str, Any]:
    active_tasks = (
        (arm,)
        if arm in SnapshotCrossAttentionDecision.TASKS
        else SnapshotCrossAttentionDecision.TASKS
    )
    batch_sizes = {"presence": 32, "count": 16}
    if smoke:
        fit = {task: rows[: min(len(rows), 32)] for task, rows in fit.items()}
        development = {task: rows[: min(len(rows), 16)] for task, rows in development.items()}
    model = SnapshotCrossAttentionDecision().to(device)
    initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    initial_hash = hashlib.sha256(
        b"".join(value.contiguous().numpy().tobytes() for _, value in sorted(initial.items()))
    ).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_score = float("inf")
    best_epoch = 0
    history = []
    gradient_cosines = []
    out = output / arm
    out.mkdir(parents=True)
    torch.save(initial, out / "initial.pt")
    best_task_probabilities: dict[str, np.ndarray] = {}
    start_time = time.perf_counter()
    train_seconds = 0.0
    evaluation_seconds = 0.0
    update_count = 0
    consumed_query_ids = {task: [] for task in active_tasks}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, epochs + 1):
        model.train()
        indices_by_task = {task: torch.randperm(len(fit[task])).tolist() for task in active_tasks}
        batches_by_task = {
            task: [
                indices_by_task[task][start : start + batch_sizes[task]]
                for start in range(0, len(indices_by_task[task]), batch_sizes[task])
            ]
            for task in active_tasks
        }
        train_losses = {task: [] for task in active_tasks}
        if len(active_tasks) == 2:
            steps = max(len(batches_by_task[task]) for task in active_tasks)
            steps_by_task = {
                task: [
                    batches_by_task[task][step % len(batches_by_task[task])]
                    for step in range(steps)
                ]
                for task in active_tasks
            }
        else:
            steps = len(batches_by_task[active_tasks[0]])
            steps_by_task = {active_tasks[0]: batches_by_task[active_tasks[0]]}
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_start = time.perf_counter()
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            losses_by_task = {}
            for task in active_tasks:
                batch_indices = steps_by_task[task][step]
                consumed_query_ids[task].extend(
                    fit[task][index]["query_id"] for index in batch_indices
                )
                image, options, targets = batch_inputs(
                    fit[task], batch_indices, features, bank, task, device
                )
                loss = F.cross_entropy(model(image, options, task=task), targets)
                train_losses[task].append(float(loss.detach().cpu()))
                losses_by_task[task] = loss
                losses.append(loss / len(active_tasks))
            if len(active_tasks) == 2 and step == 0:
                shared_parameters = [
                    *model.image_projection.parameters(),
                    *model.text_projection.parameters(),
                    *model.cross_attention.parameters(),
                    *model.query_norm.parameters(),
                ]
                gradient_cosines.append(
                    {
                        "epoch": epoch,
                        "shared_trunk_cosine": shared_gradient_cosine(
                            losses_by_task["presence"],
                            losses_by_task["count"],
                            shared_parameters,
                        ),
                    }
                )
            torch.stack(losses).sum().backward()
            if any(
                parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            ):
                raise ValueError("non-finite gradient")
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds += time.perf_counter() - train_start
        update_count += steps

        evaluation_start = time.perf_counter()
        task_probabilities = {
            task: evaluate(
                model, development[task], features, bank, task, device, batch_sizes[task]
            )
            for task in active_tasks
        }
        task_metrics = {
            task: prediction_metrics(development[task], task_probabilities[task])
            for task in active_tasks
        }
        if device.type == "cuda":
            torch.cuda.synchronize()
        evaluation_seconds += time.perf_counter() - evaluation_start
        score = float(np.mean([task_metrics[task]["macro_species_nll"] for task in active_tasks]))
        row = {
            "epoch": epoch,
            "train_ce_by_task": {
                task: float(np.mean(values)) for task, values in train_losses.items()
            },
            "validation_macro_species_nll_by_task": {
                task: task_metrics[task]["macro_species_nll"] for task in active_tasks
            },
            "validation_selection_score": score,
        }
        history.append(row)
        print(f"{arm}: epoch {epoch}/{epochs}, selector={score:.6f}", flush=True)
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_task_probabilities = {
                task: values.copy() for task, values in task_probabilities.items()
            }
            torch.save(model.state_dict(), out / "best.pt")
        if device.type == "cuda":
            torch.cuda.synchronize()

    torch.save(model.state_dict(), out / "final.pt")
    write_json(out / "training-history.json", history)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    reload_metrics = {
        task: prediction_metrics(
            development[task],
            evaluate(model, development[task], features, bank, task, device, batch_sizes[task]),
        )
        for task in active_tasks
    }
    reload_exact = all(
        np.array_equal(
            best_task_probabilities[task],
            evaluate(model, development[task], features, bank, task, device, batch_sizes[task]),
        )
        for task in active_tasks
    )
    predictions = {}
    for task in active_tasks:
        rows = []
        for query, probability in zip(
            development[task], best_task_probabilities[task], strict=True
        ):
            rows.append(
                {
                    "query_id": query["query_id"],
                    "event_id": query["event_id"],
                    "site_id": query["site_id"],
                    "species": query["species"],
                    "target": query["target"],
                    "options": query["options"],
                    "probabilities": probability.tolist(),
                    "prediction": query["options"][int(probability.argmax())],
                }
            )
        write_json(out / f"{task}-development-predictions.json", rows)
        predictions[task] = rows
    result = {
        "arm": arm,
        "active_tasks": list(active_tasks),
        "best_epoch": best_epoch,
        "selector": "mean task macro-species validation NLL; earliest strict minimum",
        "best_selector": best_score,
        "validation": reload_metrics,
        "initial_state_sha256": initial_hash,
        "trainable_parameters": trainable_parameter_count(model),
        "sampled_shared_gradient_cosines": gradient_cosines,
        "best_checkpoint_sha256": sha256_file(out / "best.pt"),
        "final_checkpoint_sha256": sha256_file(out / "final.pt"),
        "best_reload_exact": reload_exact,
        "training_seconds": time.perf_counter() - start_time,
        "train_step_seconds": train_seconds,
        "validation_seconds": evaluation_seconds,
        "optimizer_update_count": update_count,
        "peak_vram_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "training_accounting": {
            task: {
                "consumed_query_occurrences": len(consumed_query_ids[task]),
                "unique_query_ids": len({row["query_id"] for row in fit[task]}),
                "repeated_query_occurrences": len(consumed_query_ids[task])
                - len({row["query_id"] for row in fit[task]}) * epochs,
                "unique_event_ids": len({row["event_id"] for row in fit[task]}),
                "unique_site_ids": len({row["site_id"] for row in fit[task]}),
                "unique_media_paths": len(
                    {path for row in fit[task] for path in row["image_paths"]}
                ),
                "queries_by_species": {
                    species: sum(row["species"] == species for row in fit[task])
                    for species in sorted({row["species"] for row in fit[task]})
                },
            }
            for task in active_tasks
        },
        "prediction_files": [f"{task}-development-predictions.json" for task in active_tasks],
    }
    write_json(out / "result.json", result)
    if not reload_exact:
        raise ValueError(f"best checkpoint reload was not exact for arm {arm}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--cohort-sha256", default=COHORT_SHA256)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-model", type=Path, default=TEXT_MODEL_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cohort_sha256 = validate_cohort_hash(args.cohort, args.cohort_sha256)
    if args.text_model != TEXT_MODEL_DIR:
        raise ValueError("text model path must remain pinned to the audited local snapshot")
    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    torch.set_num_threads(2)
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(17)
        torch.backends.cuda.matmul.allow_tf32 = False
    features = read_features(
        args.features,
        cohort,
        allow_smoke=args.smoke,
        expected_cohort_sha256=cohort_sha256,
    )
    fit = {task: task_rows(cohort, "fit", task) for task in ("presence", "count")}
    development = {task: task_rows(cohort, "development", task) for task in ("presence", "count")}
    if args.smoke:
        event_ids = set(features)
        fit = {
            task: [row for row in rows if row["event_id"] in event_ids]
            for task, rows in fit.items()
        }
        development = {
            task: [row for row in rows if row["event_id"] in event_ids]
            for task, rows in development.items()
        }
        if not all(fit[task] and development[task] for task in fit):
            raise ValueError("smoke features must cover both tasks in both folds")
    bank, embedding_count = option_bank(device)
    args.output.mkdir(parents=True)
    config = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": sha256_file(Path(__file__)),
        "cohort_sha256": cohort_sha256,
        "feature_manifest_sha256": sha256_file(args.features / "feature-extraction-manifest.json"),
        "dino_revision": "facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056",
        "dino_weight_sha256": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
        "text_revision": f"sentence-transformers/paraphrase-MiniLM-L3-v2@{TEXT_REVISION}",
        "text_weight_sha256": TEXT_WEIGHT_SHA256,
        "text_option_embedding_count": embedding_count,
        "seed": 17,
        "arms": ["presence", "count", "joint"],
        "epochs": 1 if args.smoke else args.epochs,
        "optimizer": "AdamW lr=1e-3 weight_decay=1e-4",
        "batch_size_presence": 32,
        "batch_size_count": 16,
        "joint_loss": "equal mean of presence and count cross entropy per update",
        "model": "shared image-to-option cross-attention with independent task heads",
        "selection": "earliest strict minimum mean task macro-species validation NLL",
        "media_mask": "black-mask bottom 12 percent before pinned DINO processor",
        "features": (
            "frozen DINOv2; mean event frames per spatial token; preserve CLS and 256 patches"
        ),
        "device": str(device),
        "started_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name) for name in ("torch", "numpy", "transformers")
        },
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "fit_query_counts": {task: len(rows) for task, rows in fit.items()},
        "development_query_counts": {task: len(rows) for task, rows in development.items()},
        "publisher_validation_labels_used": False,
        "sealed_audit_used": False,
    }
    write_json(args.output / "config.json", config)
    results = {}
    for arm in ("presence", "count", "joint"):
        # Make the random initialization independent of preceding arms.
        random.seed(17)
        np.random.seed(17)
        torch.manual_seed(17)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(17)
        results[arm] = train_arm(
            arm,
            fit,
            development,
            features,
            bank,
            args.output,
            device,
            epochs=1 if args.smoke else args.epochs,
            smoke=args.smoke,
        )
    comparisons = {}
    for task, baseline, candidate in (
        ("presence", "presence", "joint"),
        ("count", "count", "joint"),
    ):
        baseline_path = args.output / baseline / f"{task}-development-predictions.json"
        candidate_path = args.output / candidate / f"{task}-development-predictions.json"
        baseline_predictions = json.loads(baseline_path.read_text(encoding="utf-8"))
        candidate_predictions = json.loads(candidate_path.read_text(encoding="utf-8"))
        baseline_ids = [row["query_id"] for row in baseline_predictions]
        candidate_ids = [row["query_id"] for row in candidate_predictions]
        expected_ids = [row["query_id"] for row in development[task]]
        if baseline_ids != candidate_ids or baseline_ids != expected_ids:
            raise ValueError(f"paired query IDs/order mismatch for {task}")
        probabilities_a = np.asarray([row["probabilities"] for row in baseline_predictions])
        probabilities_b = np.asarray([row["probabilities"] for row in candidate_predictions])
        comparisons[f"{task}_only_vs_joint"] = paired_site_bootstrap(
            development[task], probabilities_a, probabilities_b
        )
    write_json(args.output / "paired-site-bootstrap.json", comparisons)
    write_json(args.output / "results.json", results)
    config["finished_at"] = datetime.now(UTC).isoformat()
    write_json(args.output / "config.json", config)
    print(json.dumps({key: value["validation"] for key, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
