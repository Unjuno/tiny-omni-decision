"""Preflight train-only RoboCasa action prototype options under scene-group CV."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_SOURCE_REVISION = "e1e5355827e76b937255d252d053017e9a225bbd"
SEED = 17
FOLD_COUNT = 5
OPTION_COUNTS = (4, 8, 16)
ACTION_DIMS = 12
QUERY_START_FRAME = 60
FUTURE_OFFSET = 20
SAMPLE_STEP = 20
CATEGORICAL_DIMS = (4, 11)
CONTINUOUS_DIMS = (0, 1, 2, 5, 6, 7, 8, 9, 10)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def group_fold_map(
    groups: list[str], *, seed: int = SEED, folds: int = FOLD_COUNT
) -> dict[str, int]:
    unique_groups = sorted(set(str(group) for group in groups))
    if folds < 2 or len(unique_groups) < folds:
        raise ValueError("need at least one independent group per fold")
    ordered = sorted(
        unique_groups,
        key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(),
    )
    return {group: index % folds for index, group in enumerate(ordered)}


def fit_transform(
    actions: np.ndarray, fit_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(actions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != ACTION_DIMS or not np.isfinite(values).all():
        raise ValueError("actions must be a finite [rows, 12] matrix")
    fit = values[fit_indices]
    if fit.size == 0:
        raise ValueError("cannot fit action scales on an empty split")
    median = np.median(fit, axis=0)
    q25, q75 = np.quantile(fit, [0.25, 0.75], axis=0)
    scale = q75 - q25
    scale[scale < 1e-6] = 1.0
    transformed = (values - median) / scale
    # Binary control mode and gripper state use their native {-1,+1} scale.
    transformed[:, CATEGORICAL_DIMS] = values[:, CATEGORICAL_DIMS]
    active_dims = list(CONTINUOUS_DIMS) + list(CATEGORICAL_DIMS)
    return transformed[:, active_dims], median, scale


def _kmeans_plus_plus(data: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    if data.ndim != 2 or not np.isfinite(data).all() or k < 1 or k > len(data):
        raise ValueError("invalid k-means data or cluster count")
    centers = [data[int(rng.integers(len(data)))]]
    nearest_sq = np.sum((data - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        total = float(nearest_sq.sum())
        if total <= 0:
            candidate = int(np.argmax(nearest_sq))
        else:
            candidate = int(rng.choice(len(data), p=nearest_sq / total))
        centers.append(data[candidate])
        nearest_sq = np.minimum(nearest_sq, np.sum((data - data[candidate]) ** 2, axis=1))
    return np.asarray(centers, dtype=np.float64)


def fit_kmeans(
    data: np.ndarray, k: int, *, seed: int, max_iter: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = _kmeans_plus_plus(data, k, rng)
    labels = np.zeros(len(data), dtype=np.int64)
    for _ in range(max_iter):
        distances = (
            np.sum(data**2, axis=1, keepdims=True)
            + np.sum(centers**2, axis=1)[None, :]
            - 2 * data @ centers.T
        )
        new_labels = np.argmin(distances, axis=1)
        new_centers = centers.copy()
        for index in range(k):
            members = data[new_labels == index]
            if len(members):
                new_centers[index] = members.mean(axis=0)
            else:
                # Reinitialize empty options to the point least represented by any center.
                farthest_index = int(np.argmax(np.min(distances, axis=1)))
                new_centers[index] = data[farthest_index]
        converged = np.array_equal(new_labels, labels) and np.allclose(
            new_centers, centers, atol=1e-8
        )
        labels, centers = new_labels, new_centers
        if converged:
            break
    distances = (
        np.sum(data**2, axis=1, keepdims=True)
        + np.sum(centers**2, axis=1)[None, :]
        - 2 * data @ centers.T
    )
    return centers, np.argmin(distances, axis=1)


def _episode_rows(archive: tarfile.TarFile, task: str, episode_index: int) -> dict[str, list[Any]]:
    import pyarrow.parquet as pq

    member = archive.extractfile(f"lerobot/data/chunk-000/episode_{episode_index:06d}.parquet")
    if member is None:
        raise ValueError(f"missing Parquet for {task}/{episode_index}")
    return pq.read_table(member).to_pydict()


def collect_train_actions(
    manifest_path: Path, archives: dict[str, Path]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_repository_revision") != EXPECTED_SOURCE_REVISION:
        raise ValueError("unexpected RoboCasa source revision")
    expected = {item["task"]: item for item in manifest["archive_receipts"]}
    if set(archives) != set(expected):
        raise ValueError("archive task set does not match frozen manifest")
    episodes = manifest["episodes"]
    keys = [(row["task"], int(row["episode_index"])) for row in episodes]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate episode in frozen manifest")
    scene_splits: dict[str, set[str]] = defaultdict(set)
    for row in episodes:
        scene_splits[str(row["scene_group"])].add(str(row["split"]))
    if any(len(splits) != 1 for splits in scene_splits.values()):
        raise ValueError("scene group crosses frozen splits")
    records: list[dict[str, Any]] = []
    provenance = {"archive_sha256": {}, "split_manifest_sha256": sha256_file(manifest_path)}
    for task, path in sorted(archives.items()):
        observed = sha256_file(path)
        if observed != expected[task]["sha256"]:
            raise ValueError(f"archive hash mismatch for {task}")
        provenance["archive_sha256"][task] = observed
        task_episodes = [row for row in episodes if row["task"] == task and row["split"] == "train"]
        with tarfile.open(path, "r") as archive:
            for episode in task_episodes:
                episode_index = int(episode["episode_index"])
                rows = _episode_rows(archive, task, episode_index)
                if rows.get("episode_index") != [episode_index] * len(rows.get("frame_index", [])):
                    raise ValueError("episode index mismatch")
                frame_ids = rows.get("frame_index", [])
                if frame_ids != list(range(len(frame_ids))):
                    raise ValueError("frame indices are not contiguous")
                actions = np.asarray(rows["action"], dtype=np.float64)
                if actions.shape != (len(frame_ids), ACTION_DIMS) or not np.isfinite(actions).all():
                    raise ValueError("invalid action target shape or values")
                queries = np.arange(
                    QUERY_START_FRAME,
                    max(QUERY_START_FRAME, len(actions) - FUTURE_OFFSET),
                    SAMPLE_STEP,
                )
                for frame in queries:
                    records.append(
                        {
                            "task": task,
                            "episode_index": episode_index,
                            "scene_group": str(episode["scene_group"]),
                            "sample_id": f"{task}:{episode_index:06d}:{int(frame):06d}",
                            "action": actions[frame],
                        }
                    )
    return records, provenance


def _nearest_labels(data: np.ndarray, centers: np.ndarray) -> np.ndarray:
    distances = (
        np.sum(data**2, axis=1, keepdims=True)
        + np.sum(centers**2, axis=1)[None, :]
        - 2 * data @ centers.T
    )
    return np.argmin(distances, axis=1)


def evaluate_codebooks(records: list[dict[str, Any]], *, seed: int = SEED) -> dict[str, Any]:
    if not records:
        raise ValueError("no train action rows")
    groups = [str(row["scene_group"]) for row in records]
    folds_by_group = group_fold_map(groups, seed=seed)
    fold_ids = np.asarray([folds_by_group[group] for group in groups], dtype=np.int64)
    raw = np.asarray([row["action"] for row in records], dtype=np.float64)
    task_names = sorted({str(row["task"]) for row in records})
    results: dict[str, Any] = {task: {} for task in task_names}
    fold_metadata = []
    for fold in range(FOLD_COUNT):
        fit_indices = np.flatnonzero(fold_ids != fold)
        held_indices = np.flatnonzero(fold_ids == fold)
        if not len(fit_indices) or not len(held_indices):
            raise ValueError("empty group fold")
        fitted, median, scale = fit_transform(raw, fit_indices)
        fold_groups = {
            "train": len(set(groups[index] for index in fit_indices)),
            "held_out": len(set(groups[index] for index in held_indices)),
        }
        fold_metadata.append(
            {
                "fold": fold,
                **fold_groups,
                "train_rows": len(fit_indices),
                "held_out_rows": len(held_indices),
            }
        )
        for k in OPTION_COUNTS:
            centers_scaled, train_labels = fit_kmeans(
                fitted[fit_indices], k, seed=seed + 1009 * fold + 31 * k
            )
            held_labels = _nearest_labels(fitted[held_indices], centers_scaled)
            centers_raw = (
                centers_scaled * scale[list(CONTINUOUS_DIMS) + list(CATEGORICAL_DIMS)]
                + median[list(CONTINUOUS_DIMS) + list(CATEGORICAL_DIMS)]
            )
            # Categories are stored uncentered/unscaled in the transformed representation.
            active_dims = list(CONTINUOUS_DIMS) + list(CATEGORICAL_DIMS)
            categorical_positions = [active_dims.index(dim) for dim in CATEGORICAL_DIMS]
            centers_raw[:, categorical_positions] = centers_scaled[:, categorical_positions]
            held_raw = raw[held_indices]
            reconstructed = np.zeros_like(held_raw)
            reconstructed[:, active_dims] = centers_raw[held_labels]
            task_rows = [str(records[index]["task"]) for index in held_indices]
            for task in task_names:
                positions = np.asarray([value == task for value in task_rows])
                if not positions.any():
                    continue
                labels = held_labels[positions]
                counts = np.bincount(labels, minlength=k)
                train_counts = np.bincount(train_labels, minlength=k)
                prior = (train_counts + 1.0) / (train_counts.sum() + k)
                frequencies = counts / counts.sum()
                majority_accuracy = float(counts.max() / counts.sum())
                nll = float(-np.log(prior[labels]).mean())
                raw_task = held_raw[positions]
                rec_task = reconstructed[positions]
                cont_dims = list(CONTINUOUS_DIMS)
                discrete = {}
                for dim in CATEGORICAL_DIMS:
                    discrete[str(dim)] = float(
                        np.mean((raw_task[:, dim] > 0) == (rec_task[:, dim] > 0))
                    )
                results[task].setdefault(str(k), []).append(
                    {
                        "fold": fold,
                        "rows": int(positions.sum()),
                        "scene_groups": len(
                            set(
                                groups[index]
                                for index in held_indices
                                if str(records[index]["task"]) == task
                            )
                        ),
                        "occupied_options_train": int(np.count_nonzero(train_counts)),
                        "occupied_options_held_out": int(np.count_nonzero(counts)),
                        "empty_options_held_out": int(np.count_nonzero(counts == 0)),
                        "largest_held_out_option_fraction": float(frequencies.max()),
                        "majority_option_prior_accuracy": majority_accuracy,
                        "train_prior_nll_on_nearest_prototype_labels": nll,
                        "raw_continuous_mae": float(
                            np.abs(raw_task[:, cont_dims] - rec_task[:, cont_dims]).mean()
                        ),
                        "control_mode_and_gripper_sign_accuracy": discrete,
                    }
                )
    aggregated = {}
    for task, per_k in results.items():
        aggregated[task] = {}
        for k, folds in per_k.items():
            total = sum(row["rows"] for row in folds)
            aggregated[task][k] = {
                "oof_rows": total,
                "oof_scene_fold_rows": folds,
                "row_weighted_option_prior_accuracy": float(
                    sum(row["majority_option_prior_accuracy"] * row["rows"] for row in folds)
                    / total
                ),
                "row_weighted_prior_nll": float(
                    sum(
                        row["train_prior_nll_on_nearest_prototype_labels"] * row["rows"]
                        for row in folds
                    )
                    / total
                ),
                "row_weighted_raw_continuous_mae": float(
                    sum(row["raw_continuous_mae"] * row["rows"] for row in folds) / total
                ),
                "row_weighted_control_mode_sign_accuracy": float(
                    sum(
                        row["control_mode_and_gripper_sign_accuracy"]["4"] * row["rows"]
                        for row in folds
                    )
                    / total
                ),
                "row_weighted_gripper_sign_accuracy": float(
                    sum(
                        row["control_mode_and_gripper_sign_accuracy"]["11"] * row["rows"]
                        for row in folds
                    )
                    / total
                ),
            }
    return {
        "seed": seed,
        "fold_count": FOLD_COUNT,
        "option_counts": list(OPTION_COUNTS),
        "folds": fold_metadata,
        "tasks": aggregated,
    }


def _parse_archive(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("archive must be TASK=PATH")
    task, raw_path = value.split("=", 1)
    if not task or not raw_path:
        raise argparse.ArgumentTypeError("archive must be TASK=PATH")
    return task, Path(raw_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--archive", type=_parse_archive, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    archives = dict(args.archive)
    records, provenance = collect_train_actions(args.manifest, archives)
    result = {
        "schema_version": 1,
        "status": "TRAIN_ONLY_SCENE_GROUP_OOF_ACTION_PROTOTYPE_FEASIBILITY",
        "scope": {
            "source_revision": EXPECTED_SOURCE_REVISION,
            "model_loaded": False,
            "media_decoded": False,
            "training_performed": False,
            "validation_data_read": False,
            "sealed_audit_accessed": False,
            "gpu_used": False,
            "raw_examples_written": False,
            "action_mapping": (
                "nearest joint 11-active-D prototype; fit action scales and prototypes "
                "on other four train-scene folds"
            ),
            "candidate_count_rule": "fixed 4/8/16 prototypes, seed 17; no validation selection",
            "interpretation": (
                "prototype quantization and class-prior feasibility only; "
                "not model accuracy or task success"
            ),
        },
        "provenance": provenance,
        "sample_count": len(records),
        "unique_scene_groups": len({row["scene_group"] for row in records}),
        "unique_episodes": len({(row["task"], row["episode_index"]) for row in records}),
        "task_sample_counts": dict(Counter(row["task"] for row in records)),
        "fold_assignments_sha256": hashlib.sha256(
            json.dumps(
                {
                    group: fold
                    for group, fold in sorted(
                        group_fold_map([str(row["scene_group"]) for row in records]).items()
                    )
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
        "results": evaluate_codebooks(records),
    }
    result["script_sha256"] = sha256_file(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "rows": len(records),
                "groups": result["unique_scene_groups"],
            }
        )
    )


if __name__ == "__main__":
    main()
