"""Compare hard-majority and soft-vote training on Clotho's original TRAIN only.

This runner only accepts the frozen `train.json` partition and its matched
feature caches. It has no interface for calibration, validation, test, or audit
inputs. Fold-held-out uploader groups are used for internal TRAIN-only
cross-validation; results are developmental, not blind confirmation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from scripts.starss23_readout_common import binary_metrics
from tiny_omni_decision.decision import FrozenFeatureCandidateScorer

SEED = 17
FOLDS = 5
EPOCHS = 24
BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.001
HIDDEN_SIZE = 64
BOOTSTRAP_REPLICATES = 10_000


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def validate_train_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate only rows supplied by the original TRAIN partition."""
    if not rows:
        raise ValueError("TRAIN partition is empty")
    source_uploader: dict[str, str] = {}
    for row in rows:
        source_id = str(row["source_id"]).strip()
        uploader = str(row["uploader"]).strip().casefold()
        if not source_id or not uploader:
            raise ValueError("TRAIN row is missing source or uploader identity")
        votes = [str(value).strip().casefold() for value in row["votes"]]
        if len(votes) != 3 or set(votes) - {"yes", "no"}:
            raise ValueError("each TRAIN example must have exactly three binary votes")
        yes_votes = votes.count("yes")
        target = int(yes_votes >= 2)
        if int(row["target"]) != target:
            raise ValueError("stored target differs from the three-vote majority")
        previous = source_uploader.setdefault(source_id, uploader)
        if previous != uploader:
            raise ValueError("one audio source maps to multiple uploader groups")
        row["yes_vote_fraction"] = yes_votes / 3.0
        row["unanimous"] = yes_votes in {0, 3}
        row["target"] = target
        row["_uploader_group_key"] = uploader
    example_ids = [
        hashlib.sha256(f"{row['source_id']}\0{row['question']}".encode()).hexdigest()
        for row in rows
    ]
    if len(example_ids) != len(set(example_ids)):
        raise ValueError("duplicate TRAIN source/question examples")
    return rows


def assign_group_folds(
    rows: list[dict[str, Any]], *, folds: int = FOLDS, seed: int = SEED
) -> list[int]:
    """Deterministically balance uploader groups without splitting any group."""
    if folds < 2:
        raise ValueError("at least two folds are required")
    members: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        key = row.get("group_id") or row.get("_uploader_group_key")
        if key is None:
            key = str(row["uploader"]).strip().casefold()
        members[str(key)].append(index)
    if len(members) < folds:
        raise ValueError("fewer uploader groups than requested folds")

    rng = random.Random(seed)
    group_keys = list(members)
    tie_break = {key: rng.random() for key in group_keys}
    group_keys.sort(
        key=lambda key: (
            -len(members[key]),
            -abs(sum(int(rows[i]["target"]) for i in members[key])
                 - (len(members[key]) / 2)),
            tie_break[key],
        )
    )
    assigned: list[list[int]] = [[] for _ in range(folds)]
    fold_rows = [0] * folds
    fold_yes = [0] * folds
    fold_no = [0] * folds
    total_rows = len(rows)
    total_yes = sum(int(row["target"]) for row in rows)
    total_no = total_rows - total_yes
    targets = (total_rows / folds, total_yes / folds, total_no / folds)
    for key in group_keys:
        indices = members[key]
        yes = sum(int(rows[i]["target"]) for i in indices)
        no = len(indices) - yes
        costs = []
        for fold in range(folds):
            projected = (
                fold_rows[fold] + len(indices),
                fold_yes[fold] + yes,
                fold_no[fold] + no,
            )
            class_error = sum(
                ((value - target) / max(target, 1)) ** 2
                for value, target in zip(projected[1:], targets[1:], strict=True)
            )
            costs.append((fold_rows[fold], class_error, fold))
        chosen = min(costs)[2]
        assigned[chosen].append(key)
        fold_rows[chosen] += len(indices)
        fold_yes[chosen] += yes
        fold_no[chosen] += no

    group_fold = {key: fold for fold, keys in enumerate(assigned) for key in keys}
    output = []
    for row in rows:
        key = row.get("group_id") or row.get("_uploader_group_key")
        if key is None:
            key = str(row["uploader"]).strip().casefold()
        output.append(group_fold[str(key)])
    if len(output) != len(rows):
        raise ValueError("fold assignment lost rows")
    return output


def candidate_inputs(audio: torch.Tensor, question: torch.Tensor) -> torch.Tensor:
    if audio.shape != question.shape or audio.ndim != 2 or audio.shape[1] != 384:
        raise ValueError("aligned 384-dimensional audio/question features required")
    joined = torch.cat((audio, question), dim=-1)
    option_ids = torch.eye(2, dtype=joined.dtype).expand(len(joined), -1, -1)
    shared = joined[:, None, :].expand(-1, 2, -1)
    return torch.cat((shared, option_ids), dim=-1)


def normalize_candidate_features(
    features: torch.Tensor, train_indices: torch.Tensor
) -> torch.Tensor:
    """Normalize continuous embeddings while preserving categorical option IDs."""
    if (
        features.ndim != 3
        or features.shape[1:] != (2, 770)
        or train_indices.ndim != 1
        or not len(train_indices)
    ):
        raise ValueError("expected [examples, 2, 770] features and nonempty train indices")
    train_base = features[train_indices, 0, :768]
    mean = train_base.mean(dim=0)
    std = train_base.std(dim=0, unbiased=False).clamp_min(1e-6)
    normalized_base = (features[..., :768] - mean) / std
    return torch.cat((normalized_base, features[..., 768:]), dim=-1)


def fit_one_fold(
    *,
    features: torch.Tensor,
    rows: list[dict[str, Any]],
    fold_ids: list[int],
    fold: int,
    arm: str,
    output: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    train_index = torch.tensor([i for i, value in enumerate(fold_ids) if value != fold])
    validation_index = torch.tensor([i for i, value in enumerate(fold_ids) if value == fold])
    if not len(train_index) or not len(validation_index):
        raise ValueError("empty train or validation fold")

    normalized = normalize_candidate_features(features, train_index)
    y = torch.tensor([int(row["target"]) for row in rows], dtype=torch.long)
    q = torch.tensor([float(row["yes_vote_fraction"]) for row in rows], dtype=torch.float32)
    torch.manual_seed(SEED)
    model = FrozenFeatureCandidateScorer(770, HIDDEN_SIZE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    best_nll = float("inf")
    best_epoch = 0
    history = []
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        generator.manual_seed(SEED + epoch)
        order = train_index[torch.randperm(len(train_index), generator=generator)]
        train_loss_sum = 0.0
        for batch in order.split(BATCH_SIZE):
            logits = model(normalized[batch])
            if arm == "hard_majority":
                loss = F.cross_entropy(logits, y[batch])
            elif arm == "soft_vote":
                targets = torch.stack((1.0 - q[batch], q[batch]), dim=-1)
                loss = -(targets * F.log_softmax(logits, dim=-1)).sum(-1).mean()
            else:
                raise ValueError(f"unknown label arm: {arm}")
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.detach()) * len(batch)

        model.eval()
        with torch.inference_mode():
            logits = model(normalized[validation_index])
            probabilities = logits.softmax(-1)[:, 1].cpu().numpy()
        targets_np = y[validation_index].numpy()
        metrics = binary_metrics(targets_np, probabilities)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss_sum / len(train_index),
                **metrics,
            }
        )
        if metrics["nll"] < best_nll:
            best_nll = metrics["nll"]
            best_epoch = epoch
            torch.save(model.state_dict(), output / "best.pt")

    torch.save(model.state_dict(), output / "final.pt")
    model.load_state_dict(torch.load(output / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        logits = model(normalized[validation_index])
        probabilities = logits.softmax(-1)[:, 1].cpu().numpy()
    prediction_rows = []
    for local_index, global_index in enumerate(validation_index.tolist()):
        row = rows[global_index]
        predicted = int(probabilities[local_index] > 0.5)
        prediction_rows.append(
            {
                "example_id": row["example_id"],
                "group_id": row["group_id"],
                "target": int(row["target"]),
                "yes_vote_fraction": float(row["yes_vote_fraction"]),
                "unanimous": bool(row["unanimous"]),
                "probability_yes": float(probabilities[local_index]),
                "prediction": predicted,
            }
        )
    result = {
        "fold": fold,
        "arm": arm,
        "train_rows": int(len(train_index)),
        "validation_rows": int(len(validation_index)),
        "train_groups": len({rows[i]["group_id"] for i in train_index.tolist()}),
        "validation_groups": len(
            {rows[i]["group_id"] for i in validation_index.tolist()}
        ),
        "best_epoch": best_epoch,
        "best_validation_nll": best_nll,
        "best_state_sha256": sha256_bytes((output / "best.pt").read_bytes()),
        "final_state_sha256": sha256_bytes((output / "final.pt").read_bytes()),
        "seconds": time.perf_counter() - started,
        "optimizer_updates": EPOCHS * math.ceil(len(train_index) / BATCH_SIZE),
        "presentations": EPOCHS * len(train_index),
        "history": history,
    }
    return result, prediction_rows


def cluster_bootstrap_deltas(
    hard: list[dict[str, Any]], soft: list[dict[str, Any]], *, seed: int = SEED
) -> dict[str, Any]:
    """Paired uploader-cluster bootstrap over out-of-fold predictions."""
    if [row["example_id"] for row in hard] != [row["example_id"] for row in soft]:
        raise ValueError("hard/soft OOF predictions are not aligned")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(hard):
        if row["group_id"] != soft[index]["group_id"]:
            raise ValueError("hard/soft uploader identity mismatch")
        groups[row["group_id"]].append(index)
    if len(groups) < 2:
        raise ValueError("uploader bootstrap requires at least two groups")

    hard_y = np.asarray([row["target"] for row in hard], dtype=np.int64)
    hard_p = np.asarray([row["probability_yes"] for row in hard], dtype=np.float64)
    soft_p = np.asarray([row["probability_yes"] for row in soft], dtype=np.float64)
    group_ids = sorted(groups)
    rng = np.random.default_rng(seed)
    deltas: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.choice(group_ids, size=len(group_ids), replace=True)
        indices = np.concatenate([groups[group] for group in sampled])
        metrics_hard = binary_metrics(hard_y[indices], hard_p[indices])
        metrics_soft = binary_metrics(hard_y[indices], soft_p[indices])
        for metric in ("accuracy", "balanced_accuracy", "nll", "brier", "ece"):
            value_hard = metrics_hard[metric]
            value_soft = metrics_soft[metric]
            if value_hard is not None and value_soft is not None:
                deltas[metric].append(float(value_soft - value_hard))
    observed_hard = binary_metrics(hard_y, hard_p)
    observed_soft = binary_metrics(hard_y, soft_p)
    intervals = {}
    for metric, values in deltas.items():
        intervals[metric] = {
            "delta_soft_minus_hard": float(observed_soft[metric] - observed_hard[metric]),
            "percentile_95": [float(x) for x in np.quantile(values, [0.025, 0.975])],
        }
    return {
        "groups": len(group_ids),
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": seed,
        "method": "paired nonparametric bootstrap resampling uploader groups with replacement",
        "intervals": intervals,
    }


def load_train_only(
    train_json: Path, text_feature_dir: Path, audio_feature_dir: Path
) -> tuple[list[dict[str, Any]], torch.Tensor, dict[str, Any]]:
    train_bytes = train_json.read_bytes()
    rows = json.loads(train_bytes)
    text_info = json.loads((text_feature_dir / "result.json").read_text(encoding="utf-8"))
    audio_info = json.loads((audio_feature_dir / "result.json").read_text(encoding="utf-8"))
    if text_info["splits"]["train"]["input_sha256"] != sha256_bytes(train_bytes):
        raise ValueError("train JSON hash differs from the frozen text-feature manifest")
    text_path = text_feature_dir / "train.npy"
    audio_path = audio_feature_dir / "features.npy"
    if sha256_bytes(text_path.read_bytes()) != text_info["splits"]["train"]["feature_sha256"]:
        raise ValueError("frozen TRAIN text-feature hash mismatch")
    if sha256_bytes(audio_path.read_bytes()) != audio_info["feature_sha256"]:
        raise ValueError("frozen audio-feature hash mismatch")
    rows = validate_train_rows(rows)
    text = np.load(text_path, allow_pickle=False)
    audio = np.load(audio_path, allow_pickle=False)
    if text.shape != (len(rows), 384) or not np.isfinite(text).all():
        raise ValueError("frozen TRAIN text features are invalid")
    audio_rows = audio_info["rows"]
    if audio.shape != (len(audio_rows), 384) or not np.isfinite(audio).all():
        raise ValueError("frozen audio feature matrix is invalid")
    audio_lookup = {str(row["id"]): index for index, row in enumerate(audio_rows)}
    try:
        source_indices = [audio_lookup[str(row["source_id"])] for row in rows]
    except KeyError as error:
        raise ValueError("a TRAIN source is missing from frozen audio features") from error
    joined = np.concatenate((audio[source_indices], text), axis=1).astype(np.float32)
    for row in rows:
        row["group_id"] = hashlib.sha256(
            row["_uploader_group_key"].encode("utf-8")
        ).hexdigest()
        row["example_id"] = hashlib.sha256(
            f"{row['source_id']}\0{row['question']}".encode()
        ).hexdigest()
        del row["_uploader_group_key"]
    provenance = {
        "scope": "original Clotho-AQA project TRAIN partition only",
        "train_json_sha256": sha256_bytes(train_bytes),
        "text_train_feature_sha256": text_info["splits"]["train"]["feature_sha256"],
        "audio_feature_sha256": audio_info["feature_sha256"],
        "text_encoder_revision": text_info["model_revision"],
        "audio_encoder_commit": audio_info["source_commit"],
        "audio_encoder_checkpoint_sha256": audio_info["checkpoint_sha256"],
        "rows": len(rows),
        "uploader_groups": len({row["group_id"] for row in rows}),
        "unique_audio_sources": len({str(row["source_id"]) for row in rows}),
        "fold_features": (
            "frozen audio and text features; per-fold normalization uses only fold train rows"
        ),
        "heldout_policy": "five-fold uploader-group cross-validation inside original TRAIN only",
        "excluded_from_this_run": [
            "original calibration partition",
            "original validation partition",
            "publisher validation and test",
            "sealed audit",
        ],
    }
    joined_tensor = torch.from_numpy(joined)
    option_ids = torch.eye(2, dtype=joined_tensor.dtype).expand(len(joined), -1, -1)
    shared = joined_tensor[:, None, :].expand(-1, 2, -1)
    features = torch.cat((shared, option_ids), dim=-1)
    return rows, features, provenance


def run(
    train_json: Path,
    text_feature_dir: Path,
    audio_feature_dir: Path,
    output_dir: Path,
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {output_dir}")
    torch.set_num_threads(4)
    rows, features, provenance = load_train_only(train_json, text_feature_dir, audio_feature_dir)
    fold_ids = assign_group_folds(rows)
    output_dir.mkdir(parents=True, exist_ok=False)
    protocol = {
        "seed": SEED,
        "folds": FOLDS,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "hidden_size": HIDDEN_SIZE,
        "arms": ["hard_majority", "soft_vote_fraction"],
        "selector": "earliest minimum fold-validation majority-target NLL",
        "calibration": "none",
        "device": "cpu",
        "modality_inputs": "frozen EfficientAT audio + frozen MiniLM question features",
        "only_train_partition_loaded": True,
        "provenance": provenance,
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fold_ids_path = output_dir / "fold-assignment.json"
    fold_ids_path.write_text(
        json.dumps(
            [
                {"example_id": row["example_id"], "group_id": row["group_id"], "fold": fold}
                for row, fold in zip(rows, fold_ids, strict=True)
            ],
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    results = []
    predictions: dict[str, list[dict[str, Any]]] = {"hard_majority": [], "soft_vote": []}
    started = time.perf_counter()
    for fold in range(FOLDS):
        for arm in ("hard_majority", "soft_vote"):
            result, oof = fit_one_fold(
                features=features,
                rows=rows,
                fold_ids=fold_ids,
                fold=fold,
                arm=arm,
                output=output_dir / f"fold-{fold}" / arm,
            )
            results.append(result)
            predictions[arm].extend(oof)
    hard = sorted(predictions["hard_majority"], key=lambda row: row["example_id"])
    soft = sorted(predictions["soft_vote"], key=lambda row: row["example_id"])
    if len(hard) != len(rows) or len(soft) != len(rows):
        raise ValueError("OOF predictions do not cover every original TRAIN row once")
    metrics = {}
    for arm, values in (("hard_majority", hard), ("soft_vote", soft)):
        target = np.asarray([row["target"] for row in values], dtype=np.int64)
        probability = np.asarray([row["probability_yes"] for row in values], dtype=np.float64)
        vote_fraction = np.asarray([row["yes_vote_fraction"] for row in values], dtype=np.float64)
        metrics[arm] = {
            "majority_target": binary_metrics(target, probability),
            "vote_fraction_nll": float(
                -(vote_fraction * np.log(np.clip(probability, 1e-7, 1 - 1e-7))
                  + (1 - vote_fraction) * np.log(np.clip(1 - probability, 1e-7, 1 - 1e-7))).mean()
            ),
            "vote_fraction_brier": float((2 * (probability - vote_fraction) ** 2).mean()),
            "agreement_strata": {},
        }
        for unanimous in (True, False):
            idx = np.asarray([row["unanimous"] is unanimous for row in values])
            metrics[arm]["agreement_strata"]["unanimous" if unanimous else "2_to_1"] = (
                binary_metrics(target[idx], probability[idx]) if idx.any() else None
            )
    predictions_path = output_dir / "oof-predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8", newline="\n") as handle:
        for arm, values in (("hard_majority", hard), ("soft_vote", soft)):
            for row in values:
                handle.write(json.dumps({"arm": arm, **row}, sort_keys=True) + "\n")
    result = {
        "status": "COMPLETE",
        "arms": metrics,
        "paired_uploader_bootstrap_soft_minus_hard": cluster_bootstrap_deltas(hard, soft),
        "folds": results,
        "wall_seconds": time.perf_counter() - started,
        "unique_train_examples": len(rows),
        "unique_train_uploader_groups": len({row["group_id"] for row in rows}),
        "unique_train_audio_sources": len({str(row["source_id"]) for row in rows}),
        "training_example_presentations": sum(row["presentations"] for row in results),
        "optimizer_updates": sum(row["optimizer_updates"] for row in results),
        "predictions_sha256": sha256_bytes(predictions_path.read_bytes()),
        "fold_assignment_sha256": sha256_bytes(fold_ids_path.read_bytes()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": "cpu",
        "gpu_used": False,
        "external_validation_used": False,
        "sealed_audit_used": False,
        "limitation": (
            "Internal cross-validation within previously used original TRAIN records; "
            "not a fresh publisher holdout or blind quality confirmation."
        ),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--text-feature-dir", type=Path, required=True)
    parser.add_argument("--audio-feature-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.train_json, args.text_feature_dir, args.audio_feature_dir, args.output_dir)


if __name__ == "__main__":
    main()
