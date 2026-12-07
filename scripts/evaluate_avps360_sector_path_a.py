"""CPU-only leave-one-room-out Path A probe for fixed eight-sector Decisions."""

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from scripts.audit_avps360_train_annotations import CLASS_NAMES, sha256_file
from scripts.build_avps360_sector_decision_corpus import (
    AUDIO_CACHE,
    AUDIO_FEATURE_SHA256,
    SECTOR_ORDER,
    VIDEO_CACHE,
    VIDEO_FEATURE_SHA256,
)

EXPECTED_CORPUS_RESULT_SHA256 = (
    "15e85da40f95c8f5ad40c5dbd588b844b85c1ecf94b291055c4ac4988c96b1cc"
)
EXPECTED_EXAMPLES_SHA256 = (
    "1f6d0dfc6288066d42106a933e57fd0bacef3145fce4b86b932f6531605b69b1"
)
CLASS_IDS = sorted(CLASS_NAMES)
CLASS_TO_SLOT = {class_id: slot for slot, class_id in enumerate(CLASS_IDS)}
ARMS = ("audio_only", "video_only", "audio_video")
FUSION_CONTROLS = ("audio_video_audio_shuffled", "audio_video_video_shuffled")
EPOCHS = 100
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4
BOOTSTRAP_REPLICATES = 5000


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _predict(arm: str, audio: np.ndarray, video: np.ndarray, slots: np.ndarray,
             parameters: dict[str, np.ndarray]) -> np.ndarray:
    logits = parameters["bias"][slots].copy()
    if arm in {"audio_only", "audio_video"}:
        logits += np.einsum("nd,ndk->nk", audio, parameters["audio"][slots], optimize=True)
    if arm in {"video_only", "audio_video"}:
        logits += np.einsum("nsd,nd->ns", video, parameters["video"][slots], optimize=True)
    return _softmax(logits)


def _within_class_permutation(class_ids: np.ndarray, seed: int) -> np.ndarray:
    """Shuffle rows without changing the source-class/query distribution."""
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(class_ids))
    for class_id in np.unique(class_ids):
        indices = np.flatnonzero(class_ids == class_id)
        permutation[indices] = rng.permutation(indices)
    return permutation


def _metrics(probabilities: np.ndarray, targets: np.ndarray, class_ids: np.ndarray) -> dict:
    if len(targets) == 0:
        return {"n": 0}
    row_indices = np.arange(len(targets))
    predicted = probabilities.argmax(axis=1)
    target_mode = targets.argmax(axis=1)
    expected_accuracy = float(targets[row_indices, predicted].mean())
    confidence = probabilities[row_indices, predicted]
    correctness = targets[row_indices, predicted]
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = 0.0
    for bin_id in range(10):
        selected = bins == bin_id
        if selected.any():
            ece += selected.mean() * abs(confidence[selected].mean() - correctness[selected].mean())
    nll = -np.sum(targets * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1)
    brier = np.square(probabilities - targets).sum(axis=1)
    per_class = {}
    for class_id in CLASS_IDS:
        selected = class_ids == class_id
        if not selected.any():
            per_class[CLASS_NAMES[class_id]] = {"n": 0}
            continue
        ids = np.flatnonzero(selected)
        per_class[CLASS_NAMES[class_id]] = {
            "n": int(len(ids)),
            "top1_mode_accuracy": float((predicted[ids] == target_mode[ids]).mean()),
            "expected_sector_occupancy": float(correctness[ids].mean()),
            "nll": float(nll[ids].mean()),
            "brier": float(brier[ids].mean()),
        }
    class_metrics = [per_class[CLASS_NAMES[c]] for c in CLASS_IDS
                     if per_class[CLASS_NAMES[c]]["n"]]
    return {
        "n": int(len(targets)),
        "top1_mode_accuracy": float((predicted == target_mode).mean()),
        "expected_sector_occupancy": expected_accuracy,
        "nll_soft_target": float(nll.mean()),
        "brier_soft_target": float(brier.mean()),
        "ece_10bin_soft_target": float(ece),
        "macro_class_top1_mode_accuracy": float(
            np.mean([m["top1_mode_accuracy"] for m in class_metrics])
        ),
        "macro_class_expected_sector_occupancy": float(
            np.mean([m["expected_sector_occupancy"] for m in class_metrics])
        ),
        "macro_class_nll": float(np.mean([m["nll"] for m in class_metrics])),
        "macro_class_brier": float(np.mean([m["brier"] for m in class_metrics])),
        "per_class": per_class,
    }


def _init_parameters(arm: str, rng: np.random.Generator) -> dict[str, np.ndarray]:
    params = {"bias": np.zeros((len(CLASS_IDS), len(SECTOR_ORDER)), dtype=np.float64)}
    if arm in {"audio_only", "audio_video"}:
        params["audio"] = rng.normal(0, 0.01, (len(CLASS_IDS), 4 * 384, len(SECTOR_ORDER)))
    if arm in {"video_only", "audio_video"}:
        params["video"] = rng.normal(0, 0.01, (len(CLASS_IDS), 768))
    return params


def _fit_arm(arm: str, audio_train: np.ndarray, video_train: np.ndarray,
             slots_train: np.ndarray, targets_train: np.ndarray,
             audio_test: np.ndarray, video_test: np.ndarray, slots_test: np.ndarray,
             targets_test: np.ndarray, rng: np.random.Generator) -> tuple:
    params = _init_parameters(arm, rng)
    first = {key: np.zeros_like(value) for key, value in params.items()}
    second = {key: np.zeros_like(value) for key, value in params.items()}
    histories = []
    n = len(targets_train)

    for epoch in range(1, EPOCHS + 1):
        probabilities = _predict(arm, audio_train, video_train, slots_train, params)
        error = (probabilities - targets_train) / n
        gradients = {key: np.zeros_like(value) for key, value in params.items()}
        for slot in range(len(CLASS_IDS)):
            selected = slots_train == slot
            if not selected.any():
                continue
            gradients["bias"][slot] = error[selected].sum(axis=0)
            if "audio" in params:
                gradients["audio"][slot] = (
                    audio_train[selected].T @ error[selected]
                    + WEIGHT_DECAY * params["audio"][slot]
                )
            if "video" in params:
                gradients["video"][slot] = (
                    np.einsum("nsd,ns->d", video_train[selected], error[selected], optimize=True)
                    + WEIGHT_DECAY * params["video"][slot]
                )
        for key, value in params.items():
            first[key] = 0.9 * first[key] + 0.1 * gradients[key]
            second[key] = 0.999 * second[key] + 0.001 * np.square(gradients[key])
            first_hat = first[key] / (1 - 0.9**epoch)
            second_hat = second[key] / (1 - 0.999**epoch)
            params[key] = value - LEARNING_RATE * first_hat / (np.sqrt(second_hat) + 1e-8)
        if epoch in {1, 10, 20, 40, 60, 80, 100}:
            train_p = _predict(arm, audio_train, video_train, slots_train, params)
            test_p = _predict(arm, audio_test, video_test, slots_test, params)
            histories.append({
                "epoch": epoch,
                "train_nll_soft_target": _metrics(
                    train_p, targets_train, np.asarray(CLASS_IDS)[slots_train]
                )["nll_soft_target"],
                "heldout_room_nll_soft_target": _metrics(
                    test_p, targets_test, np.asarray(CLASS_IDS)[slots_test]
                )["nll_soft_target"],
            })

    return params, histories


def _normalize(train: np.ndarray, test: np.ndarray, axes: tuple[int, ...]) -> tuple:
    mean = train.mean(axis=axes)
    std = train.std(axis=axes)
    std = np.where(std < 1e-6, 1.0, std)
    return (train - mean) / std, (test - mean) / std


def _group_bootstrap(predictions: dict[str, dict[str, tuple]], rooms: list[str]) -> dict:
    rng = np.random.default_rng(1700)
    contrasts = {
        "audio_video_minus_audio_only": ("audio_video", "audio_only"),
        "audio_video_minus_video_only": ("audio_video", "video_only"),
        "audio_video_minus_audio_shuffled": (
            "audio_video", "audio_video_audio_shuffled"
        ),
        "audio_video_minus_video_shuffled": (
            "audio_video", "audio_video_video_shuffled"),
    }
    result = {"groups": rooms, "replicates": BOOTSTRAP_REPLICATES, "contrasts": {}}
    for name, (left, right) in contrasts.items():
        deltas = []
        point_left = []
        point_right = []
        for arm, output in ((left, point_left), (right, point_right)):
            all_probs = np.concatenate([predictions[arm][room][0] for room in rooms])
            all_targets = np.concatenate([predictions[arm][room][1] for room in rooms])
            output.extend(_bootstrap_metric_sums(all_probs, all_targets).tolist())
        point_delta = np.asarray(point_left) - np.asarray(point_right)
        point_count = point_left[-1]
        point_delta = point_delta[:4] / point_count
        for _ in range(BOOTSTRAP_REPLICATES):
            sampled = rng.choice(rooms, size=len(rooms), replace=True)
            left_values = np.zeros(5, dtype=np.float64)
            right_values = np.zeros(5, dtype=np.float64)
            for room in sampled:
                lprob, targets = predictions[left][room]
                rprob, _ = predictions[right][room]
                left_values += _bootstrap_metric_sums(lprob, targets)
                right_values += _bootstrap_metric_sums(rprob, targets)
            deltas.append(left_values[:4] / left_values[-1] - right_values[:4] / right_values[-1])
        intervals = np.percentile(np.asarray(deltas), [2.5, 97.5], axis=0)
        result["contrasts"][name] = {
            "point_delta": {
                metric: float(value)
                for metric, value in zip(
                    ("expected_sector_occupancy", "nll_soft_target", "brier_soft_target",
                     "top1_mode_accuracy"),
                    point_delta,
                    strict=True,
                )
            },
            "percentile_95_intervals": {
                metric: [float(intervals[0, index]), float(intervals[1, index])]
                for index, metric in enumerate(
                    ("expected_sector_occupancy", "nll_soft_target", "brier_soft_target",
                     "top1_mode_accuracy")
                )
            },
            "interpretation_limit": (
                "Six room clusters only; developmental diagnostic, not a blind audit."
            ),
        }
    return result


def _bootstrap_metric_sums(probabilities: np.ndarray, targets: np.ndarray) -> np.ndarray:
    rows = np.arange(len(targets))
    predicted = probabilities.argmax(axis=1)
    return np.asarray([
        targets[rows, predicted].sum(),
        -np.sum(targets * np.log(np.clip(probabilities, 1e-12, 1.0))),
        np.square(probabilities - targets).sum(),
        np.count_nonzero(predicted == targets.argmax(axis=1)),
        len(targets),
    ], dtype=np.float64)


def run_evaluation(corpus_dir: Path, output_dir: Path) -> dict:
    result_path = corpus_dir / "result.json"
    examples_path = corpus_dir / "examples.jsonl"
    if sha256_file(result_path) != EXPECTED_CORPUS_RESULT_SHA256:
        raise ValueError("pinned train-only sector corpus result changed")
    if sha256_file(examples_path) != EXPECTED_EXAMPLES_SHA256:
        raise ValueError("pinned train-only sector examples changed")
    corpus_receipt = json.loads(result_path.read_text(encoding="utf-8"))
    if corpus_receipt.get("candidate_options_fixed_independently_of_labels") is not True:
        raise ValueError("candidate options are not fixed independently of targets")
    if corpus_receipt.get("summary", {}).get("example_count") != 2606:
        raise ValueError("pinned corpus receipt has unexpected example count")
    examples = [
        json.loads(line) for line in examples_path.read_text(encoding="utf-8").splitlines()
    ]
    if len(examples) != 2606 or any(
        example.get("source_split") != "train" for example in examples
    ):
        raise ValueError("expected exactly 2,606 examples from source TRAIN")
    ids = [example["id"] for example in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate Decision example IDs")
    rooms = sorted({example["room"] for example in examples})
    if len(rooms) != 6:
        raise ValueError("expected exactly six recording-room groups")
    targets = np.asarray(
        [example["target_probabilities"] for example in examples], dtype=np.float64
    )
    if targets.shape != (len(examples), 8) or not np.allclose(targets.sum(axis=1), 1.0):
        raise ValueError("target distributions must be normalized over fixed eight options")
    class_ids = np.asarray([example["class_id"] for example in examples], dtype=np.int64)
    slots = np.asarray([CLASS_TO_SLOT[class_id] for class_id in class_ids], dtype=np.int64)
    row_ids = np.asarray([example["feature_row"] for example in examples], dtype=np.int64)

    video_result = json.loads((VIDEO_CACHE / "result.json").read_text(encoding="utf-8"))
    audio_result = json.loads((AUDIO_CACHE / "result.json").read_text(encoding="utf-8"))
    video_all = np.load(VIDEO_CACHE / "features.npy", mmap_mode="r")
    audio_all = np.load(AUDIO_CACHE / "features.npy", mmap_mode="r")
    if sha256_file(VIDEO_CACHE / "features.npy") != VIDEO_FEATURE_SHA256:
        raise ValueError("pinned VideoPrism feature cache changed")
    if sha256_file(AUDIO_CACHE / "features.npy") != AUDIO_FEATURE_SHA256:
        raise ValueError("pinned audio feature cache changed")
    if video_all.shape != (2720, 8, 768) or audio_all.shape != (2720, 4, 384):
        raise ValueError("pinned feature shapes changed")
    video = np.asarray(video_all[row_ids], dtype=np.float64)
    audio = np.asarray(audio_all[row_ids], dtype=np.float64).reshape(len(examples), -1)
    room_index = {room: np.asarray([i for i, ex in enumerate(examples) if ex["room"] == room])
                  for room in rooms}
    oof_predictions = {arm: {} for arm in ARMS}
    oof_control_predictions = {control: {} for control in FUSION_CONTROLS}
    fold_records = []
    history_records = []
    parameter_counts = {}
    start_time = time.perf_counter()

    for fold_index, heldout_room in enumerate(rooms):
        test_indices = room_index[heldout_room]
        train_indices = np.concatenate([room_index[room] for room in rooms if room != heldout_room])
        if set(examples[i]["recording"] for i in train_indices) & set(
            examples[i]["recording"] for i in test_indices
        ):
            raise ValueError("recording or room group crosses a fold")
        v_train, v_test = _normalize(video[train_indices], video[test_indices], (0, 1))
        a_train, a_test = _normalize(audio[train_indices], audio[test_indices], (0,))
        fold = {
            "heldout_room": heldout_room,
            "train_examples": int(len(train_indices)),
            "heldout_examples": int(len(test_indices)),
            "arms": {},
        }
        for arm in ARMS:
            rng = np.random.default_rng(17)
            params, history = _fit_arm(
                arm,
                a_train,
                v_train,
                slots[train_indices],
                targets[train_indices],
                a_test,
                v_test,
                slots[test_indices],
                targets[test_indices],
                rng,
            )
            train_predictions = _predict(arm, a_train, v_train, slots[train_indices], params)
            test_predictions = _predict(arm, a_test, v_test, slots[test_indices], params)
            train_metrics = _metrics(
                train_predictions, targets[train_indices], class_ids[train_indices]
            )
            test_metrics = _metrics(
                test_predictions, targets[test_indices], class_ids[test_indices]
            )
            fold["arms"][arm] = {
                "train_metrics": train_metrics,
                "heldout_room_metrics": test_metrics,
            }
            oof_predictions[arm][heldout_room] = (test_predictions, targets[test_indices])
            if arm == "audio_video":
                local_classes = class_ids[test_indices]
                audio_permutation = _within_class_permutation(
                    local_classes, seed=17000 + fold_index
                )
                video_permutation = _within_class_permutation(
                    local_classes, seed=18000 + fold_index
                )
                audio_shuffled = _predict(
                    "audio_video", a_test[audio_permutation], v_test,
                    slots[test_indices], params,
                )
                video_shuffled = _predict(
                    "audio_video", a_test, v_test[video_permutation],
                    slots[test_indices], params,
                )
                for control, probabilities in (
                    ("audio_video_audio_shuffled", audio_shuffled),
                    ("audio_video_video_shuffled", video_shuffled),
                ):
                    fold.setdefault("controls", {})[control] = _metrics(
                        probabilities, targets[test_indices], local_classes
                    )
                    oof_control_predictions[control][heldout_room] = (
                        probabilities, targets[test_indices]
                    )
            history_records.append({"heldout_room": heldout_room, "arm": arm, "history": history})
            parameter_counts[arm] = sum(int(value.size) for value in params.values())
        fold_records.append(fold)

    oof_metrics = {}
    prediction_rows = []
    for arm in (*ARMS, *FUSION_CONTROLS):
        source_predictions = (
            oof_predictions[arm] if arm in ARMS else oof_control_predictions[arm]
        )
        probs = np.zeros((len(examples), 8), dtype=np.float64)
        for room in rooms:
            indices = room_index[room]
            probs[indices] = source_predictions[room][0]
        oof_metrics[arm] = _metrics(probs, targets, class_ids)
        for index, example in enumerate(examples):
            prediction_rows.append({
                "example_id": example["id"],
                "room": example["room"],
                "recording": example["recording"],
                "arm": arm,
                "target_probabilities": example["target_probabilities"],
                "predicted_probabilities": [float(value) for value in probs[index]],
            })
    for arm, count in parameter_counts.items():
        expected = {
            "audio_only": 5 * 1536 * 8 + 5 * 8,
            "video_only": 5 * 768 + 5 * 8,
            "audio_video": 5 * 1536 * 8 + 5 * 768 + 5 * 8,
        }[arm]
        if count != expected:
            raise ValueError(f"unexpected {arm} head parameter count")

    predictions_by_arm_room = {
        arm: {
            room: (oof_predictions[arm][room][0], oof_predictions[arm][room][1])
            for room in rooms
        }
        for arm in ARMS
    }
    predictions_by_arm_room.update({
        control: {
            room: (
                oof_control_predictions[control][room][0],
                oof_control_predictions[control][room][1],
            )
            for room in rooms
        }
        for control in FUSION_CONTROLS
    })
    bootstrap = _group_bootstrap(predictions_by_arm_room, rooms)
    output_dir.mkdir(parents=True, exist_ok=False)
    predictions_path = output_dir / "oof-predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8", newline="\n") as file:
        for row in prediction_rows:
            file.write(json.dumps(row, sort_keys=True) + "\n")
    elapsed = time.perf_counter() - start_time
    total_base = int(video_result["parameters"]) + int(audio_result["parameters"])
    report = {
        "status": "development_only_grouped_cross_validation",
        "task": "fixed eight-sector visible sound-source region Decision",
        "data_scope": (
            "49 source-TRAIN recordings; six recording-room groups; no heldout-source "
            "or AVPS evaluation labels"
        ),
        "corpus_result_sha256": EXPECTED_CORPUS_RESULT_SHA256,
        "corpus_examples_sha256": EXPECTED_EXAMPLES_SHA256,
        "feature_hashes": {"video": VIDEO_FEATURE_SHA256, "audio": AUDIO_FEATURE_SHA256},
        "examples": len(examples),
        "unique_recordings": len({example["recording"] for example in examples}),
        "unique_video_assets": len({example["media_sha256"] for example in examples}),
        "unique_windows": len({example["window_id"] for example in examples}),
        "unique_decision_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "options": SECTOR_ORDER,
        "split_policy": "leave one of six rooms out; all recordings in a room stay together",
        "folds": fold_records,
        "oof_metrics": oof_metrics,
        "fusion_control_metrics": {
            control: oof_metrics[control] for control in FUSION_CONTROLS
        },
        "paired_room_bootstrap": bootstrap,
        "training": {
            "seed": 17,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "optimizer": "full-batch Adam",
            "selection": "none; fixed 100 epochs; no checkpoint selection or calibration",
            "heads_trainable_parameters": parameter_counts,
            "frozen_encoder_parameters_total": total_base,
            "fused_total_parameters": total_base + parameter_counts["audio_video"],
            "trainable_encoder_or_projector_parameters": 0,
        },
        "history": history_records,
        "runtime": {
            "device": "CPU",
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "elapsed_seconds": elapsed,
            "gpu_used": False,
            "cloud_used": False,
        },
        "controls": {
            "audio_only": True,
            "video_only": True,
            "audio_video_late_fusion": True,
            "fusion_audio_video_shuffled_within_class": True,
            "audio_video_shuffle": False,
            "best_checkpoint_selected": False,
            "sealed_audit_loaded": False,
            "blind_generalization_claimed": False,
        },
        "predictions_sha256": sha256_file(predictions_path),
        "evidence_limit": (
            "Only six rooms from the already-observed source TRAIN set; this cannot establish "
            "blind generalization or product quality."
        ),
    }
    (output_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_evaluation(args.corpus_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
