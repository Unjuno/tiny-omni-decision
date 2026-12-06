"""Audit RoboCasa365 stage labels and train-only temporal shortcut baselines."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_groups(
    group_ids: list[str], *, seed: int, validation_group_count: int
) -> dict[str, list[str]]:
    groups = sorted(set(group_ids))
    if validation_group_count < 1 or validation_group_count >= len(groups):
        raise ValueError("validation_group_count must leave non-empty train and validation groups")
    order = np.random.default_rng(seed).permutation(len(groups))
    validation = [groups[int(index)] for index in order[:validation_group_count]]
    train = [groups[int(index)] for index in order[validation_group_count:]]
    if set(train) & set(validation) or set(train) | set(validation) != set(groups):
        raise ValueError("group split is not a complete disjoint partition")
    return {"train_groups": sorted(train), "validation_groups": sorted(validation)}


def normalized_progress(timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if timestamps.ndim != 1 or len(timestamps) < 2 or not np.isfinite(timestamps).all():
        raise ValueError("timestamps must contain at least two finite values")
    if not np.all(np.diff(timestamps) > 0):
        raise ValueError("timestamps must be strictly increasing")
    elapsed = timestamps - timestamps[0]
    duration = float(elapsed[-1])
    if duration <= 0:
        raise ValueError("episode duration must be positive")
    return elapsed, elapsed / duration


def gaussian_class_probabilities(
    train_values: np.ndarray,
    train_labels: list[str],
    query_values: np.ndarray,
    classes: list[str],
    *,
    variance_floor: float,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    if variance_floor <= 0 or len(train_values) != len(train_labels):
        raise ValueError("invalid variance floor or misaligned training arrays")
    means: dict[str, float] = {}
    variances: dict[str, float] = {}
    priors: dict[str, float] = {}
    labels = np.asarray(train_labels, dtype=str)
    for label in classes:
        values = train_values[labels == label]
        if values.size == 0:
            raise ValueError(f"training split has no examples for class {label!r}")
        means[label] = float(values.mean())
        variances[label] = max(float(values.var()), variance_floor)
        priors[label] = float(values.size / len(labels))

    logits = np.column_stack(
        [
            np.log(priors[label])
            - 0.5 * np.log(variances[label])
            - 0.5 * (query_values - means[label]) ** 2 / variances[label]
            for label in classes
        ]
    )
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    if not np.isfinite(probabilities).all():
        raise ValueError("Gaussian temporal baseline produced non-finite probabilities")
    return probabilities, {"means": means, "variances": variances, "priors": priors}


def classification_metrics(
    labels: list[str], probabilities: np.ndarray, classes: list[str], *, bins: int = 15
) -> dict[str, Any]:
    if probabilities.shape != (len(labels), len(classes)) or not labels:
        raise ValueError("labels and probability matrix are empty or misaligned")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("probabilities must be finite and nonnegative")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("each probability row must sum to one")
    target = np.asarray([classes.index(label) for label in labels], dtype=np.int64)
    predicted = probabilities.argmax(axis=1)
    correct = predicted == target
    confidence = probabilities.max(axis=1)
    nll = -np.log(np.clip(probabilities[np.arange(len(target)), target], 1e-12, 1.0))
    one_hot = np.eye(len(classes), dtype=np.float64)[target]
    brier = ((probabilities - one_hot) ** 2).sum(axis=1)
    reliability: list[dict[str, float | int]] = []
    ece = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        mask = (confidence >= lower) & (
            (confidence < upper) if index + 1 < bins else (confidence <= upper)
        )
        if not mask.any():
            continue
        bin_accuracy = float(correct[mask].mean())
        bin_confidence = float(confidence[mask].mean())
        ece += float(mask.mean()) * abs(bin_confidence - bin_accuracy)
        reliability.append(
            {
                "count": int(mask.sum()),
                "confidence": bin_confidence,
                "accuracy": bin_accuracy,
            }
        )
    recall = {
        label: float(correct[target == index].mean())
        for index, label in enumerate(classes)
        if np.any(target == index)
    }
    return {
        "count": len(labels),
        "accuracy": float(correct.mean()),
        "macro_accuracy": float(np.mean(list(recall.values()))),
        "per_class_recall": recall,
        "nll": float(nll.mean()),
        "brier": float(brier.mean()),
        "ece15": float(ece),
        "mean_confidence": float(confidence.mean()),
        "reliability_bins": reliability,
    }


def uniform_baseline_metrics(labels: list[str], classes: list[str]) -> dict[str, Any]:
    probabilities = np.full((len(labels), len(classes)), 1.0 / len(classes))
    metrics = classification_metrics(labels, probabilities, classes)
    # Argmax over a uniform distribution breaks ties by class order. Report
    # expected random-choice accuracy instead of that arbitrary tie-break.
    metrics.update(
        {
            "accuracy": 1.0 / len(classes),
            "macro_accuracy": 1.0 / len(classes),
            "per_class_recall": {label: 1.0 / len(classes) for label in classes},
            "ece15": None,
            "reliability_bins": [],
            "accuracy_semantics": "expected accuracy of uniform random choice",
        }
    )
    return metrics


def _read_jsonl(archive: tarfile.TarFile, suffix: str) -> list[dict[str, Any]]:
    member = next(item for item in archive.getmembers() if item.name.endswith(suffix))
    source = archive.extractfile(member)
    if source is None:
        raise OSError(f"cannot read {member.name}")
    return [json.loads(line) for line in source.read().decode("utf-8").splitlines() if line]


def audit_archive(
    archive_path: Path,
    source_audit_path: Path,
    *,
    expected_sha256: str,
    seed: int,
    validation_group_count: int,
    sample_stride: int,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    actual_sha256 = sha256_file(archive_path)
    if actual_sha256 != expected_sha256:
        raise ValueError("archive SHA-256 does not match the pinned input")
    source_audit = json.loads(source_audit_path.read_text(encoding="utf-8"))
    fresh_groups = sorted(
        source_audit["fresh_scene_groups_after_all_local_archive_overlap_exclusion"]
    )
    if not fresh_groups:
        raise ValueError("source audit has no fresh scene groups")
    partition = split_groups(
        fresh_groups, seed=seed, validation_group_count=validation_group_count
    )
    assignments = {
        group: "train" for group in partition["train_groups"]
    } | {group: "validation" for group in partition["validation_groups"]}

    with tarfile.open(archive_path, "r:") as archive:
        members = archive.getmembers()
        unsafe = [
            member.name
            for member in members
            if member.name.startswith("/") or ".." in Path(member.name).parts
        ]
        if unsafe:
            raise ValueError(f"archive contains unsafe paths: {unsafe[:3]}")
        task_rows = _read_jsonl(archive, "meta/tasks.jsonl")
        task_names = {int(row["task_index"]): str(row["task"]) for row in task_rows}
        episode_metadata: dict[str, dict[str, Any]] = {}
        for member in members:
            if member.name.startswith("lerobot/extras/episode_") and member.name.endswith(
                "/ep_meta.json"
            ):
                episode = Path(member.name).parent.name.removeprefix("episode_")
                source = archive.extractfile(member)
                if source is None:
                    raise OSError(f"cannot read {member.name}")
                episode_metadata[episode] = json.load(source)

        split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
        for member in members:
            if not member.name.startswith("lerobot/data/") or not member.name.endswith(
                ".parquet"
            ):
                continue
            episode = Path(member.name).stem.removeprefix("episode_")
            metadata = episode_metadata[episode]
            group = f"{metadata.get('layout_id')}:{metadata.get('style_id')}"
            split = assignments.get(group)
            if split is None:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise OSError(f"cannot read {member.name}")
            table = pq.read_table(
                io.BytesIO(source.read()),
                columns=[
                    "timestamp",
                    "frame_index",
                    "annotation.human.subtask_stage",
                    "annotation.human.task_description",
                ],
            )
            timestamps = np.asarray(table["timestamp"].to_numpy(), dtype=np.float64)
            frames = np.asarray(table["frame_index"].to_numpy(), dtype=np.int64)
            elapsed, progress = normalized_progress(timestamps)
            stages = [
                task_names[int(value.as_py())]
                for value in table["annotation.human.subtask_stage"].combine_chunks()
            ]
            descriptions = [
                task_names[int(value.as_py())]
                for value in table["annotation.human.task_description"].combine_chunks()
            ]
            if not np.array_equal(frames, np.arange(frames[0], frames[0] + len(frames))):
                raise ValueError(f"episode {episode} has non-contiguous frame indices")
            indices = np.unique(np.r_[np.arange(0, len(frames), sample_stride), len(frames) - 1])
            for index in indices:
                split_rows[split].append(
                    {
                        "sample_id": f"episode_{episode}/frame_{int(frames[index])}",
                        "group": group,
                        "episode": episode,
                        "elapsed_seconds": float(elapsed[index]),
                        "normalized_progress": float(progress[index]),
                        "stage": stages[index],
                        "task_description": descriptions[index],
                    }
                )

    if not split_rows["train"] or not split_rows["validation"]:
        raise ValueError("group split produced an empty data split")
    classes = sorted({row["stage"] for row in split_rows["train"]})
    if set(classes) != {row["stage"] for row in split_rows["validation"]}:
        raise ValueError("train and validation stage support differs")
    train_labels = [row["stage"] for row in split_rows["train"]]
    validation_labels = [row["stage"] for row in split_rows["validation"]]
    train_counts = Counter(train_labels)
    priors = np.asarray([train_counts[label] / len(train_labels) for label in classes])
    majority = np.tile(priors, (len(validation_labels), 1))
    metrics: dict[str, Any] = {
        "uniform": uniform_baseline_metrics(validation_labels, classes),
        "train_majority_prior": classification_metrics(validation_labels, majority, classes),
    }
    fitted: dict[str, Any] = {}
    for field, variance_floor in (("elapsed_seconds", 0.1**2), ("normalized_progress", 0.03**2)):
        probabilities, parameters = gaussian_class_probabilities(
            np.asarray([row[field] for row in split_rows["train"]], dtype=np.float64),
            train_labels,
            np.asarray([row[field] for row in split_rows["validation"]], dtype=np.float64),
            classes,
            variance_floor=variance_floor,
        )
        metrics[field] = classification_metrics(validation_labels, probabilities, classes)
        fitted[field] = parameters
        for row, probability in zip(split_rows["validation"], probabilities, strict=True):
            row[f"{field}_probabilities"] = {
                label: float(value) for label, value in zip(classes, probability, strict=True)
            }
    return {
        "status": "PASS_SPLIT_AND_TEMPORAL_SHORTCUT_DIAGNOSTIC",
        "source_archive_sha256": actual_sha256,
        "source_audit_sha256": sha256_file(source_audit_path),
        "seed": seed,
        "validation_group_count": validation_group_count,
        "sample_stride_frames": sample_stride,
        "train_groups": partition["train_groups"],
        "validation_groups": partition["validation_groups"],
        "cross_split_group_overlap": 0,
        "classes": classes,
        "class_counts": {
            split: dict(Counter(row["stage"] for row in rows))
            for split, rows in split_rows.items()
        },
        "group_counts": {
            split: len({row["group"] for row in rows}) for split, rows in split_rows.items()
        },
        "episode_counts": {
            split: len({row["episode"] for row in rows}) for split, rows in split_rows.items()
        },
        "unique_task_descriptions": sorted(
            {row["task_description"] for rows in split_rows.values() for row in rows}
        ),
        "fitted_temporal_baselines": fitted,
        "validation_metrics": metrics,
        "validation_predictions": split_rows["validation"],
        "limitations": [
            "Simulator-derived labels follow a fixed task stage sequence.",
            "Normalized progress uses the complete episode duration and is an offline oracle.",
            "Validation group count may be below the provisional quality gate.",
            "The task instruction is repeated and cannot test language generalization.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-groups", type=int, default=12)
    parser.add_argument("--sample-stride-frames", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.sample_stride_frames < 1:
        parser.error("--sample-stride-frames must be positive")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {output}")
    result = audit_archive(
        args.archive.resolve(strict=True),
        args.source_audit.resolve(strict=True),
        expected_sha256=args.expected_sha256,
        seed=args.seed,
        validation_group_count=args.validation_groups,
        sample_stride=args.sample_stride_frames,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    public_result = {
        key: value for key, value in result.items() if key != "validation_predictions"
    }
    print(json.dumps(public_result, indent=2))


if __name__ == "__main__":
    main()
