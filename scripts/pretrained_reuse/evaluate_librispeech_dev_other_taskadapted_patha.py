"""Evaluate the frozen LibriSpeech Path A checkpoint on dev-other pairs."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.pretrained_reuse import fit_fleurs_transcript_patha as fitter
from tiny_omni_decision.dataset import sha256_file
from tiny_omni_decision.decision import FrozenFeatureCandidateScorer
from tiny_omni_decision.librispeech_eval import (
    metric_summary as _metric_summary,
)
from tiny_omni_decision.librispeech_eval import (
    paired_speaker_bootstrap as _paired_speaker_bootstrap,
)

CHECKPOINT_SHA256 = "e09a40be94710b58e300508664b1b6ba0dc1088d29703221ba4be587be1cbfa6"
QUESTION = "Which sentence matches the spoken audio?"


def _decode_flac(path: Path, expected_sha256: str) -> np.ndarray:
    try:
        import av
    except ImportError as error:
        raise RuntimeError("PyAV is required to decode LibriSpeech FLAC media") from error
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"FLAC SHA-256 mismatch: {path}")
    with av.open(str(path), mode="r") as container:
        if not container.streams.audio:
            raise ValueError(f"FLAC has no audio stream: {path}")
        stream = container.streams.audio[0]
        if stream.codec_context.sample_rate != 16_000 or stream.codec_context.channels != 1:
            raise ValueError(f"unexpected FLAC format: {path}")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16_000)
        chunks = []
        for frame in container.decode(stream):
            for converted in resampler.resample(frame):
                chunks.append(converted.to_ndarray().reshape(-1).astype(np.float32))
    waveform = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError(f"FLAC decoded to empty or nonfinite waveform: {path}")
    return waveform


def _audio_features(
    rows: list[dict[str, Any]],
    artifact_root: Path,
    encoder: torch.nn.Module,
    processor: Any,
    device: torch.device,
) -> dict[str, np.ndarray]:
    chunks: list[tuple[str, np.ndarray]] = []
    accumulators: dict[str, tuple[np.ndarray, int]] = {}

    def flush() -> None:
        if not chunks:
            return
        encoded = fitter._audio_chunk_features(chunks, encoder, processor, device)
        for sample_id, (weighted_sum, token_count) in encoded.items():
            total, count = accumulators.get(
                sample_id, (np.zeros(fitter.AUDIO_FEATURE_SIZE, dtype=np.float64), 0)
            )
            accumulators[sample_id] = (total + weighted_sum, count + token_count)
        chunks.clear()

    for index, row in enumerate(rows, start=1):
        sample_id = str(row["source_record_id"])
        media = row["media"][0]
        media_path = (artifact_root / media["path"]).resolve(strict=True)
        if artifact_root not in media_path.parents:
            raise ValueError(f"media path escapes artifact root: {sample_id}")
        waveform = _decode_flac(media_path, media["sha256"])
        for start in range(0, len(waveform), 16_000 * 30):
            chunks.append((sample_id, waveform[start : start + 16_000 * 30]))
            if len(chunks) >= fitter.BATCH_SIZE:
                flush()
        if index % 256 == 0:
            print(f"[audio features] {index}/{len(rows)}", flush=True)
    flush()
    if set(accumulators) != {str(row["source_record_id"]) for row in rows}:
        raise ValueError("audio features do not exactly cover the paired examples")
    return {
        f"{sample_id}.flac": np.asarray(total / count, dtype=np.float32)
        for sample_id, (total, count) in accumulators.items()
    }


def _examples(
    random_rows: list[dict[str, Any]], hard_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if len(random_rows) != len(hard_rows) or not random_rows:
        raise ValueError("paired corpora must have the same nonzero row count")
    fitter.CONDITIONS = ("random_distractors", "hard_distractors")
    examples = []
    for index, (random_row, hard_row) in enumerate(zip(random_rows, hard_rows, strict=True)):
        for key in ("id", "target", "source_record_id"):
            if random_row[key] != hard_row[key]:
                raise ValueError(f"paired {key} mismatch")
        target_index = random_row["options"].index(random_row["target"])
        if hard_row["options"].index(hard_row["target"]) != target_index:
            raise ValueError("paired target option positions differ")
        if random_row["media"][0]["sha256"] != hard_row["media"][0]["sha256"]:
            raise ValueError("paired audio identity differs")
        parts = random_row["source_record_id"].split("-")
        examples.append(
            {
                "audio_file": f"{random_row['source_record_id']}.flac",
                "sentence_id": index,
                "question": QUESTION,
                "options_by_condition": {
                    "random_distractors": random_row["options"],
                    "hard_distractors": hard_row["options"],
                },
                "target_index": target_index,
                "sample_id": str(random_row["source_record_id"]),
                "speaker_id": parts[0],
            }
        )
    return examples


def _encode_runtime_texts(
    texts: list[str], tokenizer: Any, model: torch.nn.Module, device: torch.device
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Apply the deployed Path A runtime's explicit 64-token truncation rule."""
    unique_texts = list(dict.fromkeys(texts))
    tokenized = tokenizer(unique_texts, truncation=False, padding=False)
    lengths = [len(ids) for ids in tokenized["input_ids"]]
    features: dict[str, np.ndarray] = {}
    model.eval()
    for start in range(0, len(unique_texts), 64):
        batch = unique_texts[start : start + 64]
        encoded = tokenizer(
            batch,
            max_length=64,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (
                (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            ).float().cpu()
        if pooled.shape != (len(batch), fitter.TEXT_FEATURE_SIZE) or not torch.isfinite(
            pooled
        ).all():
            raise ValueError("MiniLM produced invalid runtime text features")
        features.update(
            (text, row.numpy().astype(np.float32))
            for text, row in zip(batch, pooled, strict=True)
        )
    return features, {
        "unique_texts": len(unique_texts),
        "max_untruncated_tokens": max(lengths, default=0),
        "unique_texts_truncated_at_64": sum(length > 64 for length in lengths),
        "runtime_max_tokens": 64,
        "pooling": "attention-mask mean of final MiniLM token states",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--pair-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--recovery-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke-limit", type=int)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite output: {output}")
    if args.smoke_limit is not None and args.smoke_limit < 1:
        raise ValueError("smoke limit must be positive")
    pair_dir = args.pair_dir.resolve(strict=True)
    pair_metadata = json.loads((pair_dir / "metadata.json").read_text(encoding="utf-8"))
    random_path = pair_dir / "random-paired.jsonl"
    hard_path = pair_dir / "hard-negative.jsonl"
    if sha256_file(random_path) != pair_metadata["random_paired_sha256"]:
        raise ValueError("paired random corpus SHA-256 mismatch")
    if sha256_file(hard_path) != pair_metadata["hard_negative_sha256"]:
        raise ValueError("hard-negative corpus SHA-256 mismatch")
    random_lines = random_path.read_text(encoding="utf-8").splitlines()
    hard_lines = hard_path.read_text(encoding="utf-8").splitlines()
    random_rows = [json.loads(line) for line in random_lines]
    hard_rows = [json.loads(line) for line in hard_lines]
    examples = _examples(random_rows, hard_rows)
    if args.smoke_limit is not None:
        examples = examples[: args.smoke_limit]
        ids = {example["sample_id"] for example in examples}
        random_rows = [row for row in random_rows if row["source_record_id"] in ids]

    checkpoint = args.checkpoint.resolve(strict=True)
    recovery_path = args.recovery_report.resolve(strict=True)
    recovery = json.loads(recovery_path.read_text(encoding="utf-8"))
    if sha256_file(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("LibriSpeech joint checkpoint SHA-256 mismatch")
    if recovery["artifacts"]["joint_best_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("recovery report does not bind the expected selected checkpoint")
    if not recovery["same_seed_deterministic_replay"]["exact_weight_hash_match"]:
        raise ValueError("recovery report does not confirm deterministic checkpoint parity")
    artifact_root = args.artifact_root.resolve(strict=True)
    model_dir = args.model_dir.resolve(strict=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = datetime.now(UTC)
    wall_started = time.perf_counter()
    audio_model, processor, text_model, tokenizer, audio_count, text_count = (
        fitter._load_feature_models(model_dir, device)
    )
    audio_started = time.perf_counter()
    audio_features = _audio_features(
        random_rows, artifact_root, audio_model.encoder, processor, device
    )
    audio_seconds = time.perf_counter() - audio_started
    unique_texts = []
    for example in examples:
        unique_texts.append(f"Question: {example['question']}")
        for condition in fitter.CONDITIONS:
            unique_texts.extend(
                f"Candidate answer: {option}."
                for option in example["options_by_condition"][condition]
            )
    text_started = time.perf_counter()
    text_features, text_report = _encode_runtime_texts(
        unique_texts, tokenizer, text_model, device
    )
    text_seconds = time.perf_counter() - text_started
    rows = fitter._build_rows(examples, audio_features, text_features, audio_enabled=True)
    model = FrozenFeatureCandidateScorer(
        fitter.PAIR_FEATURE_SIZE, fitter.READOUT_HIDDEN_SIZE
    ).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    logits_by_condition = fitter._predict(model, rows, device)
    predictions: dict[str, list[dict[str, Any]]] = {
        condition: [] for condition in fitter.CONDITIONS
    }
    for condition in rows:
        logits = logits_by_condition[condition]
        probabilities = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
        for index, example in enumerate(examples):
            predicted_index = int(probabilities[index].argmax())
            row = random_rows[index] if condition == "random_distractors" else hard_rows[index]
            predictions[condition].append(
                {
                    "sample_id": example["sample_id"],
                    "speaker_id": example["speaker_id"],
                    "condition": condition,
                    "audio_sha256": row["media"][0]["sha256"],
                    "target": row["target"],
                    "target_index": example["target_index"],
                    "prediction_index": predicted_index,
                    "prediction": row["options"][predicted_index],
                    "options": row["options"],
                    "logits": logits[index].tolist(),
                    "probabilities": probabilities[index].tolist(),
                }
            )
    metrics = {condition: _metric_summary(rows) for condition, rows in predictions.items()}
    bootstrap = _paired_speaker_bootstrap(
        [{"id": example["sample_id"], "speaker_id": example["speaker_id"]} for example in examples],
        predictions,
        replicates=2000,
        seed=17,
    )
    output.mkdir(parents=True, exist_ok=False)
    prediction_files = {}
    for condition, prediction_rows in predictions.items():
        path = output / f"{condition}-predictions.jsonl"
        path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                for row in prediction_rows
            ),
            encoding="utf-8",
        )
        prediction_files[condition] = {"path": str(path), "sha256": sha256_file(path)}
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
        cwd=Path(__file__).resolve().parents[2],
    ).stdout.strip()
    report = {
        "status": (
            "smoke_complete_frozen_taskadapted_librispeech_dev_other_diagnostic"
            if args.smoke_limit is not None
            else "complete_frozen_taskadapted_librispeech_dev_other_diagnostic"
        ),
        "scope": (
            "Exposed development evaluation of the frozen selected train-clean-100 "
            "Path A checkpoint; no fitting or selection on dev-other."
        ),
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "source_commit": source_commit,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "pair_metadata_sha256": sha256_file(pair_dir / "metadata.json"),
        "recovery_report_sha256": sha256_file(recovery_path),
        "checkpoint_sha256": sha256_file(checkpoint),
        "base_models": {
            "whisper_parameters": audio_count,
            "minilm_parameters": text_count,
            "whisper_weights_sha256": fitter.AUDIO_WEIGHTS_SHA256,
            "minilm_weights_sha256": fitter.TEXT_WEIGHTS_SHA256,
        },
        "evaluation": {
            "examples_per_condition": len(examples),
            "unique_speakers": len({example["speaker_id"] for example in examples}),
            "unique_audio_assets": len(examples),
            "seed": 17,
            "device": str(device),
            "conditions": list(fitter.CONDITIONS),
            "smoke_limit": args.smoke_limit,
            "is_smoke": args.smoke_limit is not None,
            "same_ids_targets_audio_and_target_positions": True,
            "sealed_audit_loaded": False,
            "official_test_data_loaded": False,
            "training_or_calibration_performed": False,
        },
        "feature_extraction": {
            "audio_seconds": audio_seconds,
            "text_seconds": text_seconds,
            "text_feature_report": text_report,
            "text_input_policy": (
                "Use the deployed Path A runtime max_length=64 truncation for every "
                "option; retain all examples and record truncated unique text count."
            ),
            "audio_pooling": (
                "duration-weighted token mean over non-overlapping 30-second "
                "Whisper chunks, using the Path A extraction code"
            ),
        },
        "runtime": {
            "total_seconds": time.perf_counter() - wall_started,
            "peak_vram_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            ),
        },
        "metrics": metrics,
        "paired_speaker_bootstrap": bootstrap,
        "prediction_files": prediction_files,
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "metrics": metrics,
                "feature_extraction": report["feature_extraction"],
                "runtime": report["runtime"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
