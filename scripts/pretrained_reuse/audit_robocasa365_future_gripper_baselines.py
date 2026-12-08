"""Compare simple TRAIN-only baselines for a 20-frame future gripper command.

This is a dataset/task diagnostic, not a pretrained-representation or product
quality evaluation. It opens only Parquets listed in a hash-pinned TRAIN audit
receipt and creates a deterministic group-disjoint split within that TRAIN
cohort. The source's reserved validation groups are never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_REVISION = "522e4ffa3bb9d9729f79b241c65fc9e589f2659c"
MODALITY_JSON_SHA256 = "59589093ca5f946ed06328319cb43d0609492dbd6c583b1c2617803ae3e473fb"
MODALITY_PATH_LIST_SHA256 = "44bbbf320d47f392648ceb1f978820954a4905a7e28cfd92f57d65ccb1a15cdc"
HORIZON = 20
STRIDE = 20
SEED = 17
HOLDOUT_FRACTION = 0.20
UPDATES = 600
BATCH_SIZE = 2048


def query_positions(length: int, *, horizon: int = HORIZON, stride: int = STRIDE) -> np.ndarray:
    """Return non-overlapping query frames whose future target is in range."""
    if length < 1 or horizon < 1 or stride < 1:
        raise ValueError("length, horizon, and stride must be positive")
    return np.arange(0, max(0, length - horizon), stride, dtype=np.int64)


def split_groups(groups: list[str], *, seed: int = SEED) -> tuple[set[str], set[str]]:
    """Make one deterministic 80/20 split without separating shared groups."""
    unique = sorted(set(groups))
    if len(unique) < 5:
        raise ValueError("at least five unique groups are required")
    order = np.random.default_rng(seed).permutation(len(unique))
    holdout_count = max(1, int(round(len(unique) * HOLDOUT_FRACTION)))
    holdout = {unique[int(i)] for i in order[:holdout_count]}
    train = set(unique) - holdout
    if not train or train & holdout:
        raise ValueError("invalid group split")
    return train, holdout


def fit_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int = SEED,
    updates: int = UPDATES,
    batch_size: int = BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a small binary logistic readout with deterministic CPU Adam."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(y) or len(y) < 2:
        raise ValueError("features and labels must be aligned non-empty matrices")
    if not np.isfinite(x).all() or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("features must be finite and labels binary")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x = (x - mean) / scale
    x = np.column_stack((x, np.ones(len(x), dtype=np.float64)))
    weights = np.zeros(x.shape[1], dtype=np.float64)
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    rng = np.random.default_rng(seed)
    beta1, beta2 = 0.9, 0.999
    for step in range(1, updates + 1):
        indices = rng.integers(0, len(y), size=min(batch_size, len(y)))
        batch_x = x[indices]
        batch_y = y[indices]
        logits = np.clip(batch_x @ weights, -30.0, 30.0)
        probability = 1.0 / (1.0 + np.exp(-logits))
        gradient = batch_x.T @ (probability - batch_y) / len(batch_y)
        gradient[:-1] += 1e-4 * weights[:-1]
        first = beta1 * first + (1.0 - beta1) * gradient
        second = beta2 * second + (1.0 - beta2) * gradient * gradient
        corrected_first = first / (1.0 - beta1**step)
        corrected_second = second / (1.0 - beta2**step)
        weights -= 0.02 * corrected_first / (np.sqrt(corrected_second) + 1e-8)
    return weights, mean, scale


def predict_logistic(
    features: np.ndarray,
    parameters: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    weights, mean, scale = parameters
    x = (np.asarray(features, dtype=np.float64) - mean) / scale
    logits = np.clip(np.column_stack((x, np.ones(len(x)))) @ weights, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("metrics need aligned, non-empty arrays")
    pred = (p >= 0.5).astype(np.int64)
    bins = np.minimum((p * 15).astype(np.int64), 14)
    ece = 0.0
    for index in range(15):
        mask = bins == index
        if mask.any():
            ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(
            (0.5 * ((pred[y == 0] == 0).mean() + (pred[y == 1] == 1).mean()))
            if np.any(y == 0) and np.any(y == 1)
            else (pred == y).mean()
        ),
        "nll": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "brier_binary": float(np.mean((p - y) ** 2)),
        "ece_15": float(ece),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_train_receipt(receipt: dict[str, Any]) -> None:
    """Fail closed unless the pinned receipt explicitly excludes held-out data."""
    if receipt.get("source", {}).get("revision") != EXPECTED_REVISION:
        raise ValueError("TRAIN audit receipt source revision mismatch")
    frozen_split = receipt.get("frozen_split", {})
    if frozen_split.get("validation_labels_or_parquet_read") is not False:
        raise ValueError("source receipt is not TRAIN-only")
    if frozen_split.get("prior_or_reserved_episode_labels_read") is not False:
        raise ValueError("source receipt includes prior or reserved labels")
    if not receipt.get("episode_receipts"):
        raise ValueError("TRAIN receipt has no episode identities")


def _load_rows(receipt: dict[str, Any], parquet_root: Path) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    validate_train_receipt(receipt)
    arrays: dict[str, list[Any]] = {
        key: [] for key in ("state", "label", "previous_command", "task", "group", "sample_id")
    }
    seen: set[str] = set()
    for item in receipt.get("episode_receipts", []):
        if item.get("partition") not in {"atomic", "composite"}:
            raise ValueError("unexpected partition in TRAIN receipt")
        task = item.get("task")
        group = item.get("group_id")
        if not isinstance(task, str) or not isinstance(group, str):
            raise ValueError("missing task or group identity")
        source_path = item.get("parquet_source_path", "")
        expected_prefix = f"pretrain/{item['partition']}/{task}/"
        expected_file = f"episode_{item['episode_index']:06d}.parquet"
        if not source_path.startswith(expected_prefix) or not source_path.endswith(expected_file):
            raise ValueError("receipt Parquet source path does not match its TRAIN identity")
        episode_id = f"{item['partition']}/{task}/{item['episode_index']}"
        if episode_id in seen:
            raise ValueError("duplicate episode in TRAIN receipt")
        seen.add(episode_id)
        path = (
            parquet_root / item["partition"] / task / f"episode_{item['episode_index']:06d}.parquet"
        )
        if not path.is_file() or path.stat().st_size != item["parquet_bytes"]:
            raise ValueError(f"missing or size-mismatched TRAIN Parquet: {path}")
        if _sha256(path) != item["parquet_sha256"]:
            raise ValueError(f"TRAIN Parquet hash mismatch: {path}")
        table = pq.read_table(path, columns=["observation.state", "action"])
        state = np.asarray(
            table["observation.state"].combine_chunks().values.to_numpy(), dtype=np.float64
        ).reshape(-1, 16)
        action = np.asarray(
            table["action"].combine_chunks().values.to_numpy(), dtype=np.float64
        ).reshape(-1, 12)
        if len(state) != item["frames"] or len(action) != item["frames"]:
            raise ValueError(f"frame count mismatch: {path}")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError(f"non-finite values: {path}")
        queries = query_positions(len(action))
        if not len(queries):
            continue
        targets = action[queries + HORIZON, 11]
        previous = action[queries, 11]
        if not np.isin(targets, [-1.0, 1.0]).all() or not np.isin(previous, [-1.0, 1.0]).all():
            raise ValueError("unexpected gripper command values")
        arrays["state"].extend(state[queries].astype(np.float32))
        arrays["label"].extend((targets > 0).astype(np.int8))
        arrays["previous_command"].extend((previous > 0).astype(np.int8))
        arrays["task"].extend([f"{item['partition']}/{task}"] * len(queries))
        arrays["group"].extend([group] * len(queries))
        arrays["sample_id"].extend([f"{episode_id}/q{int(q)}" for q in queries])
    if len(seen) != receipt.get("scope", {}).get("train_episodes"):
        raise ValueError("episode count differs from TRAIN receipt")
    return {
        "state": np.asarray(arrays["state"], dtype=np.float32),
        "label": np.asarray(arrays["label"], dtype=np.int8),
        "previous_command": np.asarray(arrays["previous_command"], dtype=np.int8),
        "task": np.asarray(arrays["task"], dtype=str),
        "group": np.asarray(arrays["group"], dtype=str),
        "sample_id": np.asarray(arrays["sample_id"], dtype=str),
    }


def run_audit(receipt_path: Path, parquet_root: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    modality_paths = sorted(
        {
            item["parquet_source_path"].split("/lerobot/data/")[0] + "/lerobot/meta/modality.json"
            for item in receipt["episode_receipts"]
        }
    )
    modality_path_digest = hashlib.sha256(
        "\n".join(f"{path}:{MODALITY_JSON_SHA256}" for path in modality_paths).encode()
    ).hexdigest()
    if len(modality_paths) != 40 or modality_path_digest != MODALITY_PATH_LIST_SHA256:
        raise ValueError(
            "TRAIN receipt differs from the pinned 40-file modality metadata audit: "
            f"count={len(modality_paths)}, digest={modality_path_digest}"
        )
    rows = _load_rows(receipt, parquet_root)
    group_train, group_holdout = split_groups(rows["group"].tolist())
    train_mask = np.isin(rows["group"], list(group_train))
    holdout_mask = np.isin(rows["group"], list(group_holdout))
    if np.any(train_mask & holdout_mask) or not np.all(train_mask | holdout_mask):
        raise ValueError("group split does not partition the rows")
    train_tasks = sorted(set(rows["task"][train_mask]))
    if set(rows["task"][holdout_mask]) - set(train_tasks):
        raise ValueError("holdout contains an unseen task category")
    task_index = {task: index for index, task in enumerate(train_tasks)}
    task_features = np.zeros((len(rows["label"]), len(train_tasks)), dtype=np.float32)
    task_features[np.arange(len(rows["label"])), [task_index[t] for t in rows["task"]]] = 1.0
    state_task = np.column_stack((rows["state"], task_features))
    qpos_task = np.column_stack((rows["state"][:, 14:16], task_features))
    label = rows["label"].astype(np.int64)

    def eval_probabilities(probability: np.ndarray) -> dict[str, Any]:
        summary = metrics(label[holdout_mask], probability[holdout_mask])
        per_task = {}
        for task in sorted(set(rows["task"][holdout_mask])):
            mask = holdout_mask & (rows["task"] == task)
            per_task[task] = metrics(label[mask], probability[mask])
        summary["task_macro_accuracy"] = float(np.mean([v["accuracy"] for v in per_task.values()]))
        summary["task_macro_nll"] = float(np.mean([v["nll"] for v in per_task.values()]))
        summary["task_macro_brier_binary"] = float(
            np.mean([v["brier_binary"] for v in per_task.values()])
        )
        summary["tasks"] = per_task
        group_metrics = []
        for group in group_holdout:
            mask = holdout_mask & (rows["group"] == group)
            group_metrics.append(metrics(label[mask], probability[mask]))
        summary["group_macro_accuracy"] = float(np.mean([v["accuracy"] for v in group_metrics]))
        summary["holdout_groups"] = int(len(group_metrics))
        return summary

    models: dict[str, Any] = {}
    base_rate = float(label[train_mask].mean())
    models["train_prevalence"] = eval_probabilities(np.full(len(label), base_rate))
    per_task_probability = np.empty(len(label), dtype=np.float64)
    for task in train_tasks:
        mask = train_mask & (rows["task"] == task)
        # Jeffreys smoothing keeps probabilities finite for single-class tasks.
        per_task_probability[rows["task"] == task] = (label[mask].sum() + 0.5) / (mask.sum() + 1.0)
    models["task_prior"] = eval_probabilities(per_task_probability)
    persistent = (rows["previous_command"] == 1).astype(np.float64) * 0.999 + 0.0005
    models["previous_command_privileged"] = eval_probabilities(persistent)
    for name, features in (
        ("qpos_plus_task_logistic", qpos_task),
        ("full_state_plus_task_logistic", state_task),
    ):
        fit = fit_logistic(features[train_mask], label[train_mask])
        models[name] = eval_probabilities(predict_logistic(features, fit))

    result = {
        "schema_version": 1,
        "audit_id": "robocasa365-future-gripper-train-baselines-20261208",
        "status": "TRAIN_GROUP_HOLDOUT_TASK_DIAGNOSTIC_NOT_PRODUCT_QUALITY",
        "source": receipt["source"],
        "inputs": {
            "train_receipt": str(receipt_path.resolve()),
            "train_receipt_sha256": _sha256(receipt_path),
            "parquet_inventory_count": int(len(receipt["episode_receipts"])),
            "group_rows_sha256": receipt["input_hashes"].get("group_rows", []),
        },
        "protocol": {
            "scope": (
                "Pinned seed-17 TRAIN episodes only; no official validation or "
                "reserved labels opened."
            ),
            "target": "sign(action[q+20, 11]) in {-1,+1}, encoded positive as 1",
            "observable_features": (
                "observation.state at q; state[14:16] maps to gripper_qpos "
                "in the pinned official modality.json; task identity is a "
                "categorical control, not a language encoder."
            ),
            "official_modality_json_sha256_each": MODALITY_JSON_SHA256,
            "official_modality_json_files_checked_at_pinned_revision": len(modality_paths),
            "official_modality_json_path_list_sha256": modality_path_digest,
            "query_positions": (
                "q=0,20,40,... where q+20 < episode length; non-overlapping 20-frame intervals."
            ),
            "group_split": (
                "Single deterministic 80/20 split among TRAIN layout:style "
                "group IDs, seed 17; all rows from a group stay together."
            ),
            "logistic_schedule": {
                "optimizer": "Adam",
                "updates": UPDATES,
                "batch_size": BATCH_SIZE,
                "learning_rate": 0.02,
                "l2": 1e-4,
                "seed": SEED,
            },
            "metrics": (
                "Binary NLL/Brier/ECE, Accuracy and balanced Accuracy; "
                "task and group macro Accuracy are also reported."
            ),
        },
        "counts": {
            "episodes": int(len(receipt["episode_receipts"])),
            "tasks": int(len(train_tasks)),
            "groups_total": int(len(set(rows["group"]))),
            "groups_train": int(len(group_train)),
            "groups_holdout": int(len(group_holdout)),
            "queries": int(len(label)),
            "unique_queries": int(len(set(rows["sample_id"]))),
            "duplicate_query_ids": int(len(label) - len(set(rows["sample_id"]))),
            "train_queries": int(train_mask.sum()),
            "holdout_queries": int(holdout_mask.sum()),
            "train_positive": int(label[train_mask].sum()),
            "train_negative": int(train_mask.sum() - label[train_mask].sum()),
            "holdout_positive": int(label[holdout_mask].sum()),
            "holdout_negative": int(holdout_mask.sum() - label[holdout_mask].sum()),
            "train_group_ids_sha256": hashlib.sha256(
                "\n".join(sorted(group_train)).encode()
            ).hexdigest(),
            "holdout_group_ids_sha256": hashlib.sha256(
                "\n".join(sorted(group_holdout)).encode()
            ).hexdigest(),
            "holdout_sample_id_order_sha256": hashlib.sha256(
                "\n".join(rows["sample_id"][holdout_mask]).encode()
            ).hexdigest(),
        },
        "heldout_train_results": models,
        "interpretation": {
            "previous_command_privileged": (
                "Uses action[q] as a history proxy; not an admissible model "
                "input unless the deployment contract explicitly exposes "
                "the last issued command."
            ),
            "task_identity": (
                "Coarse source task ID; not equivalent to actual natural- "
                "language instruction and not evidence of text-model quality."
            ),
            "claim_limit": (
                "One exploratory TRAIN-only group holdout on demonstrated "
                "commands, not task success, supplied-option Decision "
                "quality, pretrained-representation transfer, or product "
                "multimodal quality."
            ),
            "reserved_validation_opened": False,
            "video_decoded": False,
            "model_checkpoint_loaded": False,
            "gpu_used": False,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-receipt", type=Path, required=True)
    parser.add_argument("--parquet-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(args.train_receipt, args.parquet_root, args.output)
    print(
        json.dumps(
            {"status": result["status"], "counts": result["counts"], "output": str(args.output)}
        )
    )


if __name__ == "__main__":
    main()
