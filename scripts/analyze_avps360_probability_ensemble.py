"""Evaluate one fixed probability ensemble from saved AVPS-360 TRAIN OOF outputs.

This is a CPU-only post-hoc diagnostic. It does not load data, features, or
model weights and must not be used to select a product configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.audit_avps360_train_annotations import CLASS_NAMES
from scripts.evaluate_avps360_sector_path_a import CLASS_IDS, _metrics

EXPECTED_INPUT_SHA256 = (
    "d432e00ceb1ae8f4393761084cabb8807f50f886ebffd4272be3fdb147f6fb56"
)
EXPECTED_ROWS_PER_ARM = 2606
ARM_NAMES = (
    "audio_only",
    "video_only",
    "audio_video",
    "audio_video_audio_shuffled",
    "audio_video_video_shuffled",
)
ENSEMBLE_WEIGHTS = {"audio_only": 0.5, "video_only": 0.5}
SHUFFLE_SEED = 1700
SHUFFLE_REPLICATES = 1000
ROOM_BOOTSTRAP_SEED = 1700
ROOM_BOOTSTRAP_REPLICATES = 5000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_predictions(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at line {line_number}") from exc
    return rows


def _class_id(example_id: str) -> int:
    try:
        class_id = int(example_id.rsplit(":class", 1)[1])
        if class_id not in CLASS_IDS:
            raise ValueError
        return class_id
    except (IndexError, ValueError) as exc:
        raise ValueError(f"invalid query class in example ID {example_id!r}") from exc


def align_predictions(rows: list[dict]) -> dict[str, dict[str, dict]]:
    """Validate saved OOF arms and return arm -> ID -> row without reordering."""
    by_arm: dict[str, dict[str, dict]] = {arm: {} for arm in ARM_NAMES}
    for row in rows:
        arm = row.get("arm")
        if arm not in by_arm:
            raise ValueError(f"unexpected arm: {arm!r}")
        example_id = row.get("example_id")
        if not isinstance(example_id, str) or not example_id:
            raise ValueError("missing example_id")
        if example_id in by_arm[arm]:
            raise ValueError(f"duplicate {arm} example: {example_id}")
        probabilities = np.asarray(row.get("predicted_probabilities"), dtype=np.float64)
        targets = np.asarray(row.get("target_probabilities"), dtype=np.float64)
        if probabilities.shape != (8,) or targets.shape != (8,):
            raise ValueError(f"expected eight probabilities for {example_id}")
        if not np.isfinite(probabilities).all() or not np.isfinite(targets).all():
            raise ValueError(f"non-finite probabilities for {example_id}")
        if (probabilities < 0).any() or (targets < 0).any():
            raise ValueError(f"negative probability for {example_id}")
        if not np.isclose(probabilities.sum(), 1.0, rtol=0.0, atol=1e-8):
            raise ValueError(f"predicted probabilities do not sum to one for {example_id}")
        if not np.isclose(targets.sum(), 1.0, rtol=0.0, atol=1e-8):
            raise ValueError(f"target probabilities do not sum to one for {example_id}")
        if row.get("room") is None or row.get("recording") is None:
            raise ValueError(f"missing room/recording for {example_id}")
        _class_id(example_id)
        by_arm[arm][example_id] = row

    expected_ids = set(by_arm[ARM_NAMES[0]])
    if len(expected_ids) != EXPECTED_ROWS_PER_ARM:
        raise ValueError(f"expected {EXPECTED_ROWS_PER_ARM} rows per arm; got {len(expected_ids)}")
    for arm in ARM_NAMES[1:]:
        if set(by_arm[arm]) != expected_ids:
            raise ValueError(f"example IDs do not align for {arm}")
    for example_id in expected_ids:
        reference = by_arm[ARM_NAMES[0]][example_id]
        for arm in ARM_NAMES[1:]:
            other = by_arm[arm][example_id]
            if other["room"] != reference["room"] or other["recording"] != reference["recording"]:
                raise ValueError(f"room/recording mismatch for {example_id}")
            if not np.array_equal(
                np.asarray(other["target_probabilities"], dtype=np.float64),
                np.asarray(reference["target_probabilities"], dtype=np.float64),
            ):
                raise ValueError(f"target mismatch for {example_id}")
    return by_arm


def _arrays(by_arm: dict[str, dict[str, dict]], ids: list[str]) -> tuple:
    rows = by_arm["video_only"]
    probabilities = {
        arm: np.stack([by_arm[arm][example_id]["predicted_probabilities"] for example_id in ids])
        for arm in ARM_NAMES
    }
    targets = np.stack([rows[example_id]["target_probabilities"] for example_id in ids])
    rooms = np.asarray([rows[example_id]["room"] for example_id in ids])
    recordings = np.asarray([rows[example_id]["recording"] for example_id in ids])
    class_ids = np.asarray([_class_id(example_id) for example_id in ids])
    return probabilities, targets, rooms, recordings, class_ids


def _metrics_by_room(
    probabilities: np.ndarray,
    targets: np.ndarray,
    rooms: np.ndarray,
    class_ids: np.ndarray,
) -> dict:
    result = {}
    for room in sorted(set(rooms.tolist())):
        selected = rooms == room
        result[room] = _metrics(
            probabilities[selected],
            targets[selected],
            class_ids[selected],
        )
    return result


def _metrics_by_task(probabilities: np.ndarray, targets: np.ndarray, class_ids: np.ndarray) -> dict:
    result = {}
    for class_id in CLASS_IDS:
        selected = class_ids == class_id
        if selected.any():
            result[CLASS_NAMES[class_id]] = _metrics(
                probabilities[selected], targets[selected], class_ids[selected]
            )
    return result


def _room_bootstrap_deltas(
    left: np.ndarray,
    right: np.ndarray,
    targets: np.ndarray,
    rooms: np.ndarray,
    *,
    seed: int = ROOM_BOOTSTRAP_SEED,
    replicates: int = ROOM_BOOTSTRAP_REPLICATES,
) -> dict:
    room_names = sorted(set(rooms.tolist()))
    if len(room_names) < 2:
        raise ValueError("room bootstrap requires at least two rooms")
    rng = np.random.default_rng(seed)
    metric_names = (
        "top1_mode_accuracy",
        "expected_sector_occupancy",
        "nll_soft_target",
        "brier_soft_target",
        "ece_10bin_soft_target",
    )
    values = {name: [] for name in metric_names}
    for _ in range(replicates):
        sampled = rng.choice(room_names, size=len(room_names), replace=True)
        left_probs, right_probs, sampled_targets = [], [], []
        for room in sampled:
            mask = rooms == room
            left_probs.append(left[mask])
            right_probs.append(right[mask])
            sampled_targets.append(targets[mask])
        lprob = np.concatenate(left_probs)
        rprob = np.concatenate(right_probs)
        target = np.concatenate(sampled_targets)
        classes = np.zeros(len(target), dtype=np.int64)
        lm = _metrics(lprob, target, classes)
        rm = _metrics(rprob, target, classes)
        for name in metric_names:
            values[name].append(lm[name] - rm[name])
    return {
        "groups": room_names,
        "replicates": replicates,
        "seed": seed,
        "interval_method": "percentile 2.5/97.5 over resampled room clusters",
        "deltas": {
            name: {
                "mean": float(np.mean(samples)),
                "interval_95": [float(x) for x in np.quantile(samples, [0.025, 0.975])],
            }
            for name, samples in values.items()
        },
    }


def _cross_recording_derangement(
    ids: list[str], rooms: np.ndarray, recordings: np.ndarray, class_ids: np.ndarray, *, seed: int
) -> tuple[np.ndarray, dict]:
    """Make a deterministic within-room/class row permutation with no self-record donors.

    A stratum is omitted if a cross-recording derangement is not possible. This
    preserves the distribution without silently treating a same-recording
    window as an independent audio source.
    """
    rng = np.random.default_rng(seed)
    donor = np.full(len(ids), -1, dtype=np.int64)
    eligible_strata, omitted_strata = [], []
    strata = sorted(set(zip(rooms.tolist(), class_ids.tolist(), strict=True)))
    for room, class_id in strata:
        indices = np.flatnonzero((rooms == room) & (class_ids == class_id))
        source_counts = {}
        for index in indices:
            source_counts.setdefault(recordings[index], []).append(int(index))
        if len(source_counts) < 2 or max(map(len, source_counts.values())) * 2 > len(indices):
            omitted_strata.append({"room": room, "class_id": int(class_id), "n": len(indices)})
            continue
        grouped_indices = [
            rng.permutation(source_counts[source])
            for source in sorted(source_counts)
        ]
        ordered = np.concatenate(grouped_indices)
        candidate = np.roll(ordered, len(ordered) // 2)
        if not np.all(recordings[ordered] != recordings[candidate]):
            raise AssertionError("half-cycle construction violated cross-recording condition")
        donor[ordered] = candidate
        eligible_strata.append({"room": room, "class_id": int(class_id), "n": len(indices)})
    eligible = donor >= 0
    if not eligible.any():
        raise ValueError("no eligible cross-recording rows for audio shuffle")
    for index in np.flatnonzero(eligible):
        if rooms[index] != rooms[donor[index]] or class_ids[index] != class_ids[donor[index]]:
            raise AssertionError("shuffle crossed room or task stratum")
        if recordings[index] == recordings[donor[index]]:
            raise AssertionError("shuffle donor is from the same recording")
    return donor, {
        "seed": seed,
        "eligible_rows": int(eligible.sum()),
        "omitted_rows": int((~eligible).sum()),
        "eligible_strata": eligible_strata,
        "omitted_strata": omitted_strata,
    }


def analyze(path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    input_hash = sha256_file(path)
    if input_hash != EXPECTED_INPUT_SHA256:
        raise ValueError("saved OOF predictions do not match the pinned SHA-256")
    by_arm = align_predictions(_read_predictions(path))
    input_row_count = sum(len(values) for values in by_arm.values())
    ids = sorted(by_arm["video_only"])
    probs, targets, rooms, recordings, class_ids = _arrays(by_arm, ids)
    average = 0.5 * probs["audio_only"] + 0.5 * probs["video_only"]
    uniform_smoothing = 0.5 * probs["video_only"] + 0.5 / 8.0
    evaluated = {
        "audio_only": probs["audio_only"],
        "video_only": probs["video_only"],
        "audio_video_additive": probs["audio_video"],
        "audio_video_audio_shuffled": probs["audio_video_audio_shuffled"],
        "audio_video_video_shuffled": probs["audio_video_video_shuffled"],
        "probability_average_50_50": average,
        "video_plus_uniform_50_50": uniform_smoothing,
    }
    full_metrics = {
        name: {
            "overall": _metrics(values, targets, class_ids),
            "by_task": _metrics_by_task(values, targets, class_ids),
            "by_room": _metrics_by_room(values, targets, rooms, class_ids),
        }
        for name, values in evaluated.items()
    }
    room_bootstrap = _room_bootstrap_deltas(average, probs["video_only"], targets, rooms)

    donor, shuffle_coverage = _cross_recording_derangement(
        ids, rooms, recordings, class_ids, seed=SHUFFLE_SEED
    )
    eligible = donor >= 0
    eligible_ids = [example_id for example_id, keep in zip(ids, eligible, strict=True) if keep]
    (
        eligible_probs,
        eligible_targets,
        eligible_rooms,
        eligible_recordings,
        eligible_classes,
    ) = _arrays(by_arm, eligible_ids)
    shuffled_results = []
    rng = np.random.default_rng(SHUFFLE_SEED)
    # Rebuild a valid cross-recording derangement per replicate on the fixed
    # same-ID eligible subset; the subset and all primary metrics remain fixed.
    for _replicate in range(SHUFFLE_REPLICATES):
        replicate_donor, _ = _cross_recording_derangement(
            eligible_ids,
            eligible_rooms,
            eligible_recordings,
            eligible_classes,
            seed=int(rng.integers(0, 2**32 - 1)),
        )
        if (replicate_donor < 0).any():
            raise AssertionError("eligible audio-shuffle subset changed across replicates")
        shuffled_audio = eligible_probs["audio_only"][replicate_donor]
        shuffled_mix = 0.5 * shuffled_audio + 0.5 * eligible_probs["video_only"]
        metric = _metrics(shuffled_mix, eligible_targets, eligible_classes)
        shuffled_results.append(metric)
    shuffled_summary = {}
    for key in (
        "top1_mode_accuracy",
        "expected_sector_occupancy",
        "nll_soft_target",
        "brier_soft_target",
        "ece_10bin_soft_target",
    ):
        values = np.asarray([item[key] for item in shuffled_results])
        shuffled_summary[key] = {
            "mean": float(values.mean()),
            "interval_95": [float(x) for x in np.quantile(values, [0.025, 0.975])],
        }
    original_mix_subset = 0.5 * eligible_probs["audio_only"] + 0.5 * eligible_probs["video_only"]
    shuffle_control = {
        "coverage": shuffle_coverage,
        "replicates": SHUFFLE_REPLICATES,
        "metrics_same_id_subset_unshuffled_mix": _metrics(
            original_mix_subset, eligible_targets, eligible_classes
        ),
        "metrics_random_cross_recording_audio_mix_distribution": shuffled_summary,
    }
    prediction_rows = []
    for index, example_id in enumerate(ids):
        prediction_rows.append(
            {
                "example_id": example_id,
                "room": str(rooms[index]),
                "recording": str(recordings[index]),
                "target_probabilities": targets[index].tolist(),
                "audio_only": probs["audio_only"][index].tolist(),
                "video_only": probs["video_only"][index].tolist(),
                "probability_average_50_50": average[index].tolist(),
                "video_plus_uniform_50_50": uniform_smoothing[index].tolist(),
            }
        )
    result = {
        "status": "EXPLORATORY_SOURCE_TRAIN_OOF_DIAGNOSTIC_NOT_FOR_MODEL_SELECTION",
        "task": "AVPS-360 visible sound-source region over eight sectors",
        "input_path": str(path),
        "input_sha256": input_hash,
        "input_rows": input_row_count,
        "examples_per_arm": len(ids),
        "example_id_set_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "source_split": (
            "official source TRAIN only; leave-one-room-out OOF; "
            "non-blind development diagnostic"
        ),
        "rooms": sorted(set(rooms.tolist())),
        "recordings": int(len(set(recordings.tolist()))),
        "probability_ensemble_weights": ENSEMBLE_WEIGHTS,
        "selection_or_tuning": (
            "none; single fixed arithmetic mean and fixed video/uniform comparator"
        ),
        "no_training_or_model_inference": True,
        "validation_or_sealed_audit_accessed": False,
        "gpu_used": False,
        "metrics": full_metrics,
        "probability_average_minus_video_room_bootstrap": room_bootstrap,
        "cross_recording_audio_shuffle": shuffle_control,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    pred_path = output_dir / "ensemble-predictions.jsonl"
    pred_path.write_text(
        "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in prediction_rows),
        encoding="utf-8",
        newline="\n",
    )
    result_path = output_dir / "result.json"
    result["ensemble_predictions_sha256"] = sha256_file(pred_path)
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    result["result_sha256"] = sha256_file(result_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.predictions, args.output_dir)
    print(
        json.dumps(
            {
                "status": result["status"],
                "input_sha256": result["input_sha256"],
                "examples_per_arm": result["examples_per_arm"],
                "metrics": {
                    name: values["overall"]
                    for name, values in result["metrics"].items()
                },
                "output_dir": str(args.output_dir),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
