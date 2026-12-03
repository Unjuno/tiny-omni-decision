"""Fit one seed-17 Path A readout on frozen exact-length LibriSpeech choices."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.pretrained_reuse import fit_fleurs_transcript_patha as fitter
from scripts.pretrained_reuse.build_librispeech_exact_length_task import sha256_file
from tiny_omni_decision.dataset import sha256_file as repository_sha256

TRAIN_SHA256 = "e1c068a77d89f40b028954a3f5fc0bc340273a2cc1b011bd6b86d556c2a19164"
VALIDATION_SHA256 = "275216551a02203bc9159ebd2cc1046d7a0160203ee66c17f36ed6e6f146838c"
CONDITION = "exact_wordcount_hard"
EVALUATION_CONDITIONS = ("random_distractors", "hard_distractors", CONDITION)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _load_audio_features(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        ids = [str(value) for value in cache["ids"]]
        features = cache["features"].astype(np.float32)
    if len(ids) != len(set(ids)) or features.shape != (len(ids), 384):
        raise ValueError("invalid audio feature cache")
    return dict(zip(ids, features, strict=True))


def _load_text_features(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        texts = [str(value) for value in cache["texts"]]
        features = cache["features"].astype(np.float32)
    if len(texts) != len(set(texts)) or features.shape != (len(texts), 384):
        raise ValueError("invalid text feature cache")
    return dict(zip(texts, features, strict=True))


def _canonical(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "audio_file": f"{row['sample_id']}.flac",
            "sentence_id": index,
            "question": fitter.QUESTION,
            "options_by_condition": row["options_by_condition"],
            "target_index": int(row["target_index"]),
            "sample_id": row["sample_id"],
            "speaker_id": row["speaker_id"],
        }
        for index, row in enumerate(rows)
    ]


def fit(
    *,
    train_jsonl: Path,
    validation_jsonl: Path,
    audio_train_cache: Path,
    audio_validation_cache: Path,
    text_cache: Path,
    output: Path,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if repository_sha256(train_jsonl) != TRAIN_SHA256:
        raise ValueError("exact-length train task SHA-256 mismatch")
    if repository_sha256(validation_jsonl) != VALIDATION_SHA256:
        raise ValueError("exact-length validation task SHA-256 mismatch")
    train_source = _read_jsonl(train_jsonl)
    validation_source = _read_jsonl(validation_jsonl)
    if len(train_source) != 13_902 or len(validation_source) != 3_467:
        raise ValueError("exact-length task row counts changed")
    train = _canonical(train_source)
    validation = _canonical(validation_source)
    audio_train = _load_audio_features(audio_train_cache)
    audio_validation = _load_audio_features(audio_validation_cache)
    text = _load_text_features(text_cache)
    if not {row["audio_file"] for row in train} <= audio_train.keys():
        raise ValueError("train audio cache does not cover the frozen train rows")
    if not {row["audio_file"] for row in validation} <= audio_validation.keys():
        raise ValueError("validation audio cache does not cover frozen validation rows")

    output.mkdir(parents=True, exist_ok=False)
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    started = datetime.now(UTC).isoformat()
    task_started = time.perf_counter()
    torch.set_num_threads(4)
    fitter.CONDITIONS = (CONDITION,)
    train_rows = fitter._build_rows(train, audio_train, text, audio_enabled=True)
    validation_fit_rows = fitter._build_rows(validation, audio_validation, text, audio_enabled=True)
    fit_result = fitter._fit_arm(
        "exact-length-joint", train_rows, validation_fit_rows, torch.device("cpu"), output
    )

    # Evaluate the selected checkpoint on all frozen validation conditions after selection.
    fitter.CONDITIONS = EVALUATION_CONDITIONS
    validation_eval_rows = fitter._build_rows(
        validation, audio_validation, text, audio_enabled=True
    )
    logits = fitter._predict(fit_result["model"], validation_eval_rows, torch.device("cpu"))
    grouped = fitter._aggregate_groups(validation_eval_rows, logits)
    predictions_path = output / "validation-predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8", newline="\n") as stream:
        for condition in EVALUATION_CONDITIONS:
            values = validation_eval_rows[condition]
            probabilities = torch.softmax(torch.from_numpy(logits[condition]), dim=-1).numpy()
            for index, sample_id in enumerate(row["sample_id"] for row in validation_source):
                probability = probabilities[index].tolist()
                prediction = int(np.argmax(probability))
                stream.write(
                    json.dumps(
                        {
                            "condition": condition,
                            "sample_id": sample_id,
                            "target_index": int(values["targets"][index]),
                            "prediction_index": prediction,
                            "probabilities": probability,
                            "correct": prediction == int(values["targets"][index]),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )

    report = {
        "status": "complete_exact_length_frozen_feature_patha_fit",
        "started_at_utc": started,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "source_git_commit": source_commit,
        "seed": fitter.SEED,
        "task": "four-choice exact transcript match, exact word count where eligible",
        "training_condition": CONDITION,
        "training_configuration": {
            "max_epochs": fitter.MAX_EPOCHS,
            "patience": fitter.PATIENCE,
            "min_delta": fitter.MIN_DELTA,
            "learning_rate": fitter.LEARNING_RATE,
            "weight_decay": fitter.WEIGHT_DECAY,
            "brier_loss_weight": fitter.BRIER_WEIGHT,
            "optimizer": "AdamW",
            "selection": "minimum exposed validation group NLL on exact_wordcount_hard only",
        },
        "examples": {
            "train_rows": len(train),
            "train_unique_audio_assets": len({row["audio_file"] for row in train}),
            "validation_rows": len(validation),
            "validation_unique_audio_assets": len({row["audio_file"] for row in validation}),
            "validation_exact_wordcount_rows": sum(
                row["exact_wordcount_status"] == "EXACT_WORDCOUNT" for row in validation_source
            ),
            "validation_legacy_hard_fallback_rows": sum(
                row["exact_wordcount_status"] == "LEGACY_HARD_FALLBACK" for row in validation_source
            ),
        },
        "encoders": {
            "audio": {
                "name": "openai/whisper-tiny",
                "revision": fitter.AUDIO_MODEL_REVISION,
                "weights_sha256": fitter.AUDIO_WEIGHTS_SHA256,
                "frozen_features_reused": True,
            },
            "text": {
                "name": "sentence-transformers/paraphrase-MiniLM-L3-v2",
                "revision": fitter.TEXT_MODEL_REVISION,
                "weights_sha256": fitter.TEXT_WEIGHTS_SHA256,
                "frozen_features_reused": True,
            },
        },
        "readout": {
            "trainable_parameters": fit_result["trainable_parameters"],
            "selected_epoch": fit_result["best_epoch"],
            "best_checkpoint_sha256": fit_result["best_checkpoint_sha256"],
            "reload_prediction_parity": fit_result["checkpoint_reload_prediction_parity"],
        },
        "selected_validation_metrics": {
            CONDITION: grouped[CONDITION]["metrics"],
        },
        "post_selection_validation_metrics": {
            condition: grouped[condition]["metrics"] for condition in EVALUATION_CONDITIONS
        },
        "training_history": fit_result["history"],
        "optimizer_updates": fit_result["optimizer_updates"],
        "fit_seconds": fit_result["fit_seconds"],
        "prediction_file": str(predictions_path),
        "input_sha256": {
            "train": sha256_file(train_jsonl),
            "validation": sha256_file(validation_jsonl),
            "train_audio_cache": sha256_file(audio_train_cache),
            "validation_audio_cache": sha256_file(audio_validation_cache),
            "text_cache": sha256_file(text_cache),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "CPU",
            "cuda_used": False,
            "cloud_cost_usd": 0,
            "elapsed_seconds": time.perf_counter() - task_started,
        },
        "sealed_audit_opened": False,
        "interpretation_limit": (
            "Validation was used for early stopping and checkpoint selection; these metrics are "
            "development evidence, not a blind estimate. Donor-source reuse may couple rows."
        ),
    }
    (output / "training-history.json").write_text(
        json.dumps(fit_result["history"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report["prediction_sha256"] = sha256_file(predictions_path)
    report_path = output / "run-report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--train-audio-cache", type=Path, required=True)
    parser.add_argument("--validation-audio-cache", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = fit(
        train_jsonl=args.train,
        validation_jsonl=args.validation,
        audio_train_cache=args.train_audio_cache,
        audio_validation_cache=args.validation_audio_cache,
        text_cache=args.text_cache,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "selected_epoch": report["readout"]["selected_epoch"],
                "validation_metrics": report["post_selection_validation_metrics"],
                "runtime": report["runtime"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
