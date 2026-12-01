"""Recover Path A history and evaluate saved LibriSpeech readouts from frozen caches."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.pretrained_reuse import fit_fleurs_transcript_patha as fitter
from scripts.pretrained_reuse.fit_librispeech_train_clean100_patha import (
    _canonical_examples,
    _speaker_bootstrap,
)
from scripts.pretrained_reuse.librispeech_train_clean100_data import load_jsonl
from tiny_omni_decision.dataset import sha256_file


def _read_npz(path: Path, key_field: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        keys = archive[key_field].tolist()
        values = archive["features"]
        if len(keys) != len(values) or len(set(keys)) != len(keys):
            raise ValueError(f"feature cache key/value mismatch: {path.name}")
        return {str(key): row for key, row in zip(keys, values, strict=True)}


def _fit_or_load(
    name: str,
    train_rows: dict[str, dict[str, Any]],
    validation_rows: dict[str, dict[str, Any]],
    device: torch.device,
    output: Path,
) -> dict[str, Any]:
    return fitter._fit_arm(name, train_rows, validation_rows, device, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    run_dir = args.run_dir.resolve(strict=True)
    prepared = args.prepared_dir.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((run_dir / "effective-config.json").read_text(encoding="utf-8"))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(4)
    train_source = load_jsonl(prepared / "train-examples.jsonl")
    validation_source = load_jsonl(prepared / "validation-examples.jsonl")
    if (
        sha256_file(prepared / "train-examples.jsonl")
        != config["task_file_hashes"]["train-examples.jsonl"]
        or sha256_file(prepared / "validation-examples.jsonl")
        != config["task_file_hashes"]["validation-examples.jsonl"]
    ):
        raise ValueError("prepared task corpus differs from original run config")
    train = _canonical_examples(train_source)
    validation = _canonical_examples(validation_source)
    train_audio = _read_npz(run_dir / "train-audio-features.npz", "ids")
    validation_audio = _read_npz(run_dir / "validation-audio-features.npz", "ids")
    text_features = _read_npz(run_dir / "text-features.npz", "texts")
    if set(train_audio) != {row["audio_file"] for row in train}:
        raise ValueError("training audio-feature cache does not match fixed task IDs")
    if set(validation_audio) != {row["audio_file"] for row in validation}:
        raise ValueError("validation audio-feature cache does not match fixed task IDs")

    train_rows = fitter._build_rows(train, train_audio, text_features, audio_enabled=True)
    validation_rows = fitter._build_rows(
        validation, validation_audio, text_features, audio_enabled=True
    )
    train_text_rows = fitter._build_rows(train, train_audio, text_features, audio_enabled=False)
    validation_text_rows = fitter._build_rows(
        validation, validation_audio, text_features, audio_enabled=False
    )
    train_started = time.perf_counter()
    joint = _fit_or_load("joint", train_rows, validation_rows, device, output)
    text_only = _fit_or_load("text-only", train_text_rows, validation_text_rows, device, output)
    replay_seconds = time.perf_counter() - train_started
    original_hashes = {
        "joint": sha256_file(run_dir / "joint-best.pt"),
        "text_only": sha256_file(run_dir / "text-only-best.pt"),
    }
    replay_hashes = {
        "joint": joint["best_checkpoint_sha256"],
        "text_only": text_only["best_checkpoint_sha256"],
    }
    exact_replay = original_hashes == replay_hashes
    if not exact_replay:
        raise RuntimeError(
            "same-seed replay changed the original selected checkpoint hashes"
        )

    zero_nll, zero_logits, zero_groups = fitter._evaluate(
        joint["model"], validation_text_rows, device
    )
    shuffled_audio, shuffle_report = fitter.shuffle_audio_between_groups(
        validation, validation_audio
    )
    shuffled_rows = fitter._build_rows(
        validation, shuffled_audio, text_features, audio_enabled=True
    )
    shuffled_nll, shuffled_logits, shuffled_groups = fitter._evaluate(
        joint["model"], shuffled_rows, device
    )
    speaker_by_group = {
        index: str(row["speaker_id"]) for index, row in enumerate(validation_source)
    }
    bootstrap = {
        contrast: {
            condition: _speaker_bootstrap(
                left[condition], right[condition], speaker_by_group
            )
            for condition in fitter.CONDITIONS
        }
        for contrast, left, right in (
            ("joint_minus_text_only", joint["group_metrics"], text_only["group_metrics"]),
            ("joint_minus_zero_audio", joint["group_metrics"], zero_groups),
            ("joint_minus_shuffled_audio", joint["group_metrics"], shuffled_groups),
        )
    }
    metrics = {
        "joint": {
            condition: values["metrics"]
            for condition, values in joint["group_metrics"].items()
        },
        "text_only": {
            condition: values["metrics"]
            for condition, values in text_only["group_metrics"].items()
        },
        "joint_zero_audio": {
            condition: values["metrics"] for condition, values in zero_groups.items()
        },
        "joint_utterance_shuffled_audio": {
            condition: values["metrics"] for condition, values in shuffled_groups.items()
        },
    }
    predictions = output / "validation-predictions.jsonl"
    fitter._serialize_predictions(
        predictions, validation, validation_rows, joint["logits"], "joint"
    )
    fitter._serialize_predictions(
        predictions,
        validation,
        validation_text_rows,
        text_only["logits"],
        "text_only",
        append=True,
    )
    fitter._serialize_predictions(
        predictions,
        validation,
        validation_text_rows,
        zero_logits,
        "joint_zero_audio",
        append=True,
    )
    fitter._serialize_predictions(
        predictions,
        validation,
        shuffled_rows,
        shuffled_logits,
        "joint_utterance_shuffled_audio",
        append=True,
        audio_source_by_filename=shuffle_report["mapping"],
    )
    report = {
        "status": "recovered_after_postfit_report_schema_error",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "recovery_reason": (
            "Training completed and checkpoints/caches were saved; "
            "final metric bootstrap used the wrong ECE key."
        ),
        "original_run_dir": str(run_dir),
        "effective_config_sha256": sha256_file(run_dir / "effective-config.json"),
        "same_seed_deterministic_replay": {
            "purpose": (
                "Recover epoch history and verify checkpoint parity; "
                "not a new hyperparameter experiment."
            ),
            "device": args.device,
            "seconds": replay_seconds,
            "original_best_checkpoint_sha256": original_hashes,
            "replay_best_checkpoint_sha256": replay_hashes,
            "exact_weight_hash_match": exact_replay,
        },
        "train_history": {"joint": joint["history"], "text_only": text_only["history"]},
        "fit_seconds": {"joint": joint["fit_seconds"], "text_only": text_only["fit_seconds"]},
        "optimizer_updates": {
            "joint": joint["optimizer_updates"],
            "text_only": text_only["optimizer_updates"],
        },
        "best_epochs": {"joint": joint["best_epoch"], "text_only": text_only["best_epoch"]},
        "validation_metrics": metrics,
        "speaker_cluster_bootstrap": bootstrap,
        "audio_interventions": {
            "zero_audio_macro_nll": zero_nll,
            "utterance_shuffled_audio_macro_nll": shuffled_nll,
            "shuffle_policy": shuffle_report["policy"],
            "shuffle_mapping_sha256": shuffle_report["mapping_sha256"],
        },
        "artifacts": {
            "validation_predictions_sha256": sha256_file(predictions),
            "joint_best_sha256": sha256_file(joint["best_path"]),
            "text_only_best_sha256": sha256_file(text_only["best_path"]),
            "training_history_sha256": None,
        },
        "limits": [
            "Development validation was used for checkpoint selection and is not blind.",
            "This is exact transcript matching on read audiobooks, not general audio QA.",
            "This audio task establishes no image, video, sensor, or joint AV performance.",
            "The replay reused the same data, features, and model-selection policy.",
        ],
    }
    history_path = output / "training-history.json"
    history_path.write_text(
        json.dumps(report["train_history"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report["artifacts"]["training_history_sha256"] = sha256_file(history_path)
    report_path = output / "recovery-report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(report_path),
                      "best_epochs": report["best_epochs"],
                      "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
