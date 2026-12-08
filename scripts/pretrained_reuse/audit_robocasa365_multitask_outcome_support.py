"""Audit reward and terminal targets in an already frozen RoboCasa TRAIN cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_episode(reward_values: list[float], done_values: list[bool]) -> dict[str, Any]:
    if any(value is None for value in done_values):
        raise ValueError("done contains null values")
    rewards = np.asarray(reward_values, dtype=np.float64)
    done = np.asarray(done_values, dtype=np.bool_)
    if rewards.ndim != 1 or done.ndim != 1 or rewards.size == 0 or rewards.size != done.size:
        raise ValueError("reward/done arrays must be non-empty, one-dimensional, and aligned")
    if not np.isfinite(rewards).all():
        raise ValueError("reward contains non-finite values")
    done_indices = np.flatnonzero(done)
    reward_indices = np.flatnonzero(rewards != 0)
    return {
        "frames": int(rewards.size),
        "reward_positive_frames": int(np.count_nonzero(rewards > 0)),
        "reward_negative_frames": int(np.count_nonzero(rewards < 0)),
        "reward_nonzero_frames": int(np.count_nonzero(rewards != 0)),
        "reward_sum": float(rewards.sum()),
        "reward_value_counts": dict(
            sorted(Counter(str(float(value)) for value in rewards).items())
        ),
        "reward_at_final_frame": float(rewards[-1]),
        "reward_nonzero_at_final_frame": bool(rewards[-1] != 0),
        "reward_nonzero_at_done_frames": int(np.count_nonzero(rewards[done])),
        "first_reward_frame_fraction": (
            float(reward_indices[0] / max(1, rewards.size - 1)) if reward_indices.size else None
        ),
        "done_true_frames": int(done.sum()),
        "done_true_at_final_frame": bool(
            done_indices.size and done_indices[-1] == rewards.size - 1
        ),
        "done_true_only_at_final_frame": bool(
            done_indices.size == 1 and done_indices[0] == rewards.size - 1
        ),
    }


def audit_cache(
    *, action_audit_path: Path, parquet_root: Path, output_path: Path
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing report: {output_path}")
    prior = json.loads(action_audit_path.read_text(encoding="utf-8"))
    if prior.get("status") != "TRAIN_ONLY_MULTITASK_ACTION_SUPPORT_AUDIT_NOT_MODEL_QUALITY":
        raise ValueError("input is not the expected frozen TRAIN-only action audit")
    if prior.get("source", {}).get("revision") != "522e4ffa3bb9d9729f79b241c65fc9e589f2659c":
        raise ValueError("unexpected pinned RoboCasa source revision")
    receipts = prior.get("episode_receipts")
    if not isinstance(receipts, list) or len(receipts) != 1700:
        raise ValueError("expected the frozen 1,700-episode TRAIN receipt set")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - runtime dependency gate
        raise RuntimeError("pyarrow is required for local Parquet inspection") from exc

    totals = Counter()
    task_totals: dict[str, Counter] = defaultdict(Counter)
    episode_summaries: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for receipt in receipts:
        partition, task, episode = (
            receipt["partition"],
            receipt["task"],
            int(receipt["episode_index"]),
        )
        identity = (partition, task, episode)
        if identity in seen:
            raise ValueError("duplicate episode in frozen TRAIN receipts")
        seen.add(identity)
        path = parquet_root / partition / task / f"episode_{episode:06d}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen TRAIN Parquet: {path}")
        if sha256_file(path) != receipt["parquet_sha256"]:
            raise ValueError(f"Parquet hash differs from frozen receipt: {path}")
        table = pq.read_table(path, columns=["next.reward", "next.done"])
        summary = summarize_episode(
            table.column("next.reward").combine_chunks().to_pylist(),
            table.column("next.done").combine_chunks().to_pylist(),
        )
        if summary["frames"] != receipt["frames"]:
            raise ValueError(f"row count differs from frozen receipt: {path}")
        task_key = f"{partition}/{task}"
        for key, value in summary.items():
            if key == "reward_value_counts":
                totals.setdefault(key, Counter()).update(value)
                task_totals[task_key].setdefault(key, Counter()).update(value)
                continue
            if key.startswith("reward_") or key in {"done_true_frames", "frames"}:
                totals[key] += value
                task_totals[task_key][key] += value
        for key in (
            "done_true_at_final_frame",
            "done_true_only_at_final_frame",
        ):
            if summary[key]:
                totals[key] += 1
                task_totals[task_key][key] += 1
        episode_summaries.append(
            {"partition": partition, "task": task, "episode_index": episode, **summary}
        )

    task_count = len(task_totals)
    if task_count != 40:
        raise ValueError(f"expected 40 frozen tasks, found {task_count}")
    output = {
        "status": "TRAIN_ONLY_REWARD_DONE_SUPPORT_AUDIT_NOT_MODEL_QUALITY",
        "source": prior["source"],
        "inputs": {
            "action_audit_sha256": sha256_file(action_audit_path),
            "parquet_root": str(parquet_root),
            "all_parquet_hashes_matched_frozen_receipts": True,
        },
        "scope": {
            "train_episodes": len(episode_summaries),
            "train_tasks": task_count,
            "train_groups": prior["scope"]["train_groups_observed"],
            "validation_payloads_read": False,
            "prior_or_reserved_labels_read": False,
            "model_fit_or_evaluation": False,
            "gpu_used": False,
        },
        "pooled_train": {
            key: dict(sorted(value.items())) if isinstance(value, Counter) else value
            for key, value in sorted(totals.items())
        },
        "per_task_train": {
            key: {
                metric: dict(sorted(counts.items())) if isinstance(counts, Counter) else counts
                for metric, counts in sorted(value.items())
            }
            for key, value in sorted(task_totals.items())
        },
        "episode_summaries": sorted(
            episode_summaries, key=lambda row: (row["partition"], row["task"], row["episode_index"])
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action-audit", type=Path, required=True)
    parser.add_argument("--parquet-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_cache(
        action_audit_path=args.action_audit, parquet_root=args.parquet_root, output_path=args.output
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "episodes": result["scope"]["train_episodes"],
                "tasks": result["scope"]["train_tasks"],
                "pooled_train": result["pooled_train"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
