"""Read-only audit of fixed RoboCasa365 action-label support and dependence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def audit_action_labels(feature_path: Path, metadata_path: Path) -> dict[str, Any]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = metadata.get("feature_file_sha256")
    actual = _sha256(feature_path)
    if actual != expected:
        raise ValueError("feature archive SHA-256 does not match metadata")
    if metadata.get("status") != "PASS_FROZEN_VIDEO_STATE_ACTION_FEATURE_EXTRACTION":
        raise ValueError("unexpected feature metadata status")

    result: dict[str, Any] = {
        "status": "PASS_ROBOCASA365_ACTION_LABEL_SUPPORT_AUDIT",
        "feature_file_sha256": actual,
        "feature_metadata_sha256": _sha256(metadata_path),
        "method": {
            "action_duplicate_rounding_decimals": 5,
            "constant_dimension_threshold": 1e-8,
            "adjacent_query_cosine": "per adjacent query pair within episode, then median",
            "scope": "fixed extracted TRAIN and validation cache only; no refit or media decode",
        },
        "splits": {},
    }
    with np.load(feature_path, allow_pickle=False) as archive:
        for split in ("train", "validation"):
            names = {name: archive[f"{split}_{name}"] for name in (
                "actions", "task_indices", "episode_ids", "group_ids", "query_frames", "sample_ids"
            )}
            actions = np.asarray(names["actions"], dtype=np.float64)
            task_ids = names["task_indices"]
            episode_ids = names["episode_ids"].astype(str)
            group_ids = names["group_ids"].astype(str)
            query_frames = names["query_frames"]
            sample_ids = names["sample_ids"].astype(str)
            if actions.ndim != 2 or not np.isfinite(actions).all():
                raise ValueError(f"{split} actions must be a finite 2D array")
            aligned = (task_ids, episode_ids, group_ids, query_frames, sample_ids)
            if not all(len(array) == len(actions) for array in aligned):
                raise ValueError(f"{split} arrays have inconsistent row counts")
            if len(set(sample_ids)) != len(sample_ids):
                raise ValueError(f"{split} sample IDs are not unique")

            tasks: dict[str, Any] = {}
            task_order = list(metadata["samples_by_task"][split])
            for task_index, task_name in enumerate(task_order):
                indices = np.flatnonzero(task_ids == task_index)
                y = actions[indices]
                eps, counts = np.unique(episode_ids[indices], return_counts=True)
                query_pairs: list[tuple[np.ndarray, np.ndarray]] = []
                for episode in eps:
                    local = indices[episode_ids[indices] == episode]
                    local = local[np.argsort(query_frames[local], kind="stable")]
                    for left, right in zip(local[:-1], local[1:], strict=True):
                        query_pairs.append((actions[left], actions[right]))
                if query_pairs:
                    left = np.stack([pair[0] for pair in query_pairs])
                    right = np.stack([pair[1] for pair in query_pairs])
                    denom = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
                    cosine = np.divide(
                        np.sum(left * right, axis=1), denom,
                        out=np.zeros_like(denom), where=denom > 1e-12,
                    )
                    adjacent_cosine_median = float(np.median(cosine))
                else:
                    adjacent_cosine_median = None
                std = np.std(y, axis=0)
                tasks[task_name] = {
                    "samples": int(len(indices)),
                    "episodes": int(len(eps)),
                    "groups": int(len(set(group_ids[indices]))),
                    "queries_per_episode": {
                        "min": int(counts.min()), "max": int(counts.max()),
                        "median": float(np.median(counts)),
                    } if len(counts) else None,
                    "unique_action_vectors_rounded_1e-5": int(
                        len(np.unique(np.round(y, 5), axis=0))
                    ),
                    "duplicate_action_fraction_rounded_1e-5": float(
                        1.0 - len(np.unique(np.round(y, 5), axis=0)) / len(y)
                    ) if len(y) else None,
                    "constant_action_dimensions": np.flatnonzero(std <= 1e-8).astype(int).tolist(),
                    "action_std_by_dimension": std.tolist(),
                    "adjacent_query_action_cosine_median": adjacent_cosine_median,
                    "adjacent_query_pairs": int(len(query_pairs)),
                }
            result["splits"][split] = {
                "samples": int(len(actions)),
                "unique_episodes": int(len(set(episode_ids))),
                "unique_groups": int(len(set(group_ids))),
                "tasks": tasks,
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {args.output}")
    result = audit_action_labels(args.features, args.feature_metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, indent=2, default=_json_default) + "\n"
    args.output.write_text(serialized, encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
