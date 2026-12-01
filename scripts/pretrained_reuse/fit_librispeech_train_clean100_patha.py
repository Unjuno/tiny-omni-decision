"""Fit frozen-encoder audio+text transcript-choice Path A on LibriSpeech train-clean-100."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import yaml
from transformers import WhisperFeatureExtractor

from scripts.pretrained_reuse import fit_fleurs_transcript_patha as fitter
from scripts.pretrained_reuse.librispeech_train_clean100_data import (
    load_jsonl,
    validate_frozen_task_splits,
)
from tiny_omni_decision.dataset import sha256_file

ARCHIVE_SHA256 = "d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2"
ARCHIVE_MD5 = "2a93770f6d5c6c964bc36631d331a522"
ARCHIVE_BYTES = 6_387_309_499
PREPARED_FILES = {
    "corpus-split-manifest.jsonl": (
        "42eff72b4e6894f6c48b028828b1d282a536f1b95c01e02524cb7e1923f103f2"
    ),
    "split-report.json": "64a05914c9377d871dd1db3a9f5a4df435b852f3562a123fa833a621462c2fd7",
    "train-examples.jsonl": "a4d171d36237b44972361ccb0985889a98ddab47731173ddf2aca7ee3559e78c",
    "validation-examples.jsonl": "df2d590b97af91a847f0982c20d1e88a449d289327678f632504db560bcfb6ed",
}


def _hash_archive(path: Path) -> dict[str, Any]:
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
            md5.update(block)
            size += len(block)
    result = {"bytes": size, "sha256": sha.hexdigest(), "md5": md5.hexdigest()}
    if result != {"bytes": ARCHIVE_BYTES, "sha256": ARCHIVE_SHA256, "md5": ARCHIVE_MD5}:
        raise ValueError("LibriSpeech archive does not match the frozen SLR12 source pin")
    return result


def _decode_flac(payload: bytes) -> np.ndarray:
    with av.open(io.BytesIO(payload), mode="r") as container:
        if not container.streams.audio:
            raise ValueError("FLAC archive member has no audio stream")
        stream = container.streams.audio[0]
        if stream.codec_context.sample_rate != 16_000 or stream.codec_context.channels != 1:
            raise ValueError("LibriSpeech source audio is not 16 kHz mono")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16_000)
        chunks = []
        for frame in container.decode(stream):
            for converted in resampler.resample(frame):
                chunks.append(converted.to_ndarray().reshape(-1).astype(np.float32))
    waveform = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    if not len(waveform) or not np.isfinite(waveform).all():
        raise ValueError("empty or nonfinite decoded FLAC waveform")
    return waveform


def _extract_features(
    archive: Path,
    examples: list[dict[str, Any]],
    encoder: torch.nn.Module,
    processor: WhisperFeatureExtractor,
    device: torch.device,
    *,
    max_examples: int | None = None,
    progress_label: str = "audio",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    wanted = examples if max_examples is None else examples[:max_examples]
    by_member = {
        f"{row['speaker_id']}/{row['chapter_id']}/{row['sample_id']}.flac": row
        for row in wanted
    }
    if len(by_member) != len(wanted):
        raise ValueError("duplicate FLAC member identity in task rows")
    features: dict[str, np.ndarray] = {}
    accumulators: dict[str, tuple[np.ndarray, int]] = {}
    chunks: list[tuple[str, np.ndarray]] = []
    seen: set[str] = set()
    encoded_chunks = 0
    duration_samples = 0
    started = time.perf_counter()

    def flush() -> None:
        nonlocal encoded_chunks
        if not chunks:
            return
        output = fitter._audio_chunk_features(chunks, encoder, processor, device)
        encoded_chunks += len(chunks)
        for sample_id, (weighted_sum, token_count) in output.items():
            previous, previous_count = accumulators.get(
                sample_id, (np.zeros(fitter.AUDIO_FEATURE_SIZE, dtype=np.float64), 0)
            )
            accumulators[sample_id] = (
                previous + weighted_sum,
                previous_count + token_count,
            )
        chunks.clear()

    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or "/" not in member.name:
                continue
            parts = member.name.split("/")
            try:
                offset = parts.index("train-clean-100")
            except ValueError:
                continue
            relative = "/".join(parts[offset + 1 :])
            row = by_member.get(relative)
            if row is None:
                continue
            sample_id = row["sample_id"]
            if sample_id in seen:
                raise ValueError(f"duplicate FLAC archive member: {sample_id}")
            stream = tar.extractfile(member)
            if stream is None:
                raise ValueError(f"cannot read FLAC archive member: {sample_id}")
            waveform = _decode_flac(stream.read())
            seen.add(sample_id)
            duration_samples += len(waveform)
            for start in range(0, len(waveform), 16_000 * 30):
                chunks.append((sample_id, waveform[start : start + 16_000 * 30]))
                if len(chunks) >= fitter.BATCH_SIZE:
                    flush()
            if len(seen) % 256 == 0:
                print(
                    f"[{progress_label}] utterances={len(seen)}/{len(wanted)} "
                    f"chunks={encoded_chunks} elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
        flush()
    missing_ids = {
        row["sample_id"]
        for row in by_member.values()
        if row["sample_id"] not in seen
    }
    if missing_ids:
        raise ValueError(f"pinned train archive lacks {len(missing_ids)} requested utterances")
    for sample_id, (weighted_sum, token_count) in accumulators.items():
        features[sample_id] = np.asarray(weighted_sum / token_count, dtype=np.float32)
    if set(features) != seen or any(
        value.shape != (fitter.AUDIO_FEATURE_SIZE,) or not np.isfinite(value).all()
        for value in features.values()
    ):
        raise ValueError("Whisper feature output is incomplete or invalid")
    elapsed = time.perf_counter() - started
    return features, {
        "utterances": len(features),
        "encoded_30s_chunks": encoded_chunks,
        "decoded_audio_hours": duration_samples / 16_000 / 3600,
        "seconds": elapsed,
        "utterances_per_second": len(features) / elapsed if elapsed else None,
        "pooling": "duration-weighted mean over every non-overlapping 30s Whisper chunk",
    }


def _canonical_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fitter.CONDITIONS = ("random_distractors", "hard_distractors")
    result = []
    for index, row in enumerate(rows):
        result.append(
            {
                "audio_file": f"{row['sample_id']}.flac",
                "sentence_id": index,
                "question": fitter.QUESTION,
                "options_by_condition": row["options_by_condition"],
                "target_index": int(row["target_index"]),
                "sample_id": row["sample_id"],
                "speaker_id": row["speaker_id"],
            }
        )
    return result


def _speaker_bootstrap(
    left: dict[str, Any],
    right: dict[str, Any],
    speakers_by_group: dict[int, str],
    *,
    replicates: int = 2_000,
) -> dict[str, Any]:
    if left["group_ids"] != right["group_ids"] or not np.array_equal(
        left["targets"], right["targets"]
    ):
        raise ValueError("speaker bootstrap predictions are not paired")
    speakers = [speakers_by_group[int(group)] for group in left["group_ids"]]
    unique_speakers = sorted(set(speakers))
    groups_by_speaker = {
        speaker: np.asarray([i for i, value in enumerate(speakers) if value == speaker])
        for speaker in unique_speakers
    }
    rng = np.random.default_rng(17)
    diffs = {name: [] for name in ("accuracy", "nll", "brier", "ece_15")}
    for _ in range(replicates):
        sampled = rng.choice(unique_speakers, size=len(unique_speakers), replace=True)
        indices = np.concatenate([groups_by_speaker[speaker] for speaker in sampled])
        left_metrics = fitter.metric_summary(
            left["probabilities"][indices], left["targets"][indices]
        )
        right_metrics = fitter.metric_summary(
            right["probabilities"][indices], right["targets"][indices]
        )
        for metric in diffs:
            diffs[metric].append(float(left_metrics[metric]) - float(right_metrics[metric]))
    return {
        "unit": "speaker",
        "speaker_count": len(unique_speakers),
        "replicates": replicates,
        "seed": 17,
        "contrast": "left_minus_right",
        "percentile_95_ci": {
            key: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            for key, values in diffs.items()
        },
    }


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=repository_root
        / "configs/pretrained_reuse/librispeech_train_clean_100_patha_v1.yaml",
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke-limit", type=int)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    archive, prepared, model_dir = (
        args.archive.resolve(strict=True),
        args.prepared_dir.resolve(strict=True),
        args.model_dir.resolve(strict=True),
    )
    config_file = args.config.resolve(strict=True)
    contract = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if (
        contract["experiment_id"] != "librispeech-train-clean-100-transcript-choice-patha-v1"
        or contract["seed"] != 17
        or contract["source"]["archive_sha256"] != ARCHIVE_SHA256
        or contract["source"]["prepared_train_sha256"] != PREPARED_FILES["train-examples.jsonl"]
        or contract["source"]["prepared_validation_sha256"]
        != PREPARED_FILES["validation-examples.jsonl"]
        or contract["training"]["max_epochs"] != fitter.MAX_EPOCHS
        or contract["training"]["patience"] != fitter.PATIENCE
        or contract["training"]["min_delta"] != fitter.MIN_DELTA
        or contract["training"]["learning_rate"] != fitter.LEARNING_RATE
        or contract["training"]["weight_decay"] != fitter.WEIGHT_DECAY
        or contract["training"]["brier_loss_weight"] != fitter.BRIER_WEIGHT
        or contract["model"]["audio_revision"] != fitter.AUDIO_MODEL_REVISION
        or contract["model"]["audio_weights_sha256"] != fitter.AUDIO_WEIGHTS_SHA256
        or contract["model"]["text_revision"] != fitter.TEXT_MODEL_REVISION
        or contract["model"]["text_weights_sha256"] != fitter.TEXT_WEIGHTS_SHA256
    ):
        raise ValueError("experiment config differs from the pinned source/trainer contract")
    archive_hash = _hash_archive(archive)
    for name, expected in PREPARED_FILES.items():
        if sha256_file(prepared / name) != expected:
            raise ValueError(f"prepared task file changed: {name}")
    corpus = load_jsonl(prepared / "corpus-split-manifest.jsonl")
    train_source = load_jsonl(prepared / "train-examples.jsonl")
    validation_source = load_jsonl(prepared / "validation-examples.jsonl")
    integrity = validate_frozen_task_splits(corpus, train_source, validation_source)
    if integrity["train_examples"] != 13_902 or integrity["validation_examples"] != 3_467:
        raise ValueError("frozen task split counts changed")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(4)
    torch.manual_seed(17)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(UTC).isoformat()
    task_started = time.perf_counter()
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source_status = subprocess.run(
        ["git", "status", "--short"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    config = {
        "config_file": str(config_file),
        "config_file_sha256": sha256_file(config_file),
        "config_contract": contract,
        "experiment_id": "librispeech-train-clean-100-transcript-choice-patha-v1",
        "seed": 17,
        "task": (
            "four-choice exact transcript matching with random and "
            "phonetic/lexical/length hard negatives"
        ),
        "train_examples": integrity["train_examples"],
        "validation_examples": integrity["validation_examples"],
        "validation_selector": (
            "minimum mean validation group NLL across random and hard conditions"
        ),
        "max_epochs": fitter.MAX_EPOCHS,
        "patience": fitter.PATIENCE,
        "min_delta": fitter.MIN_DELTA,
        "learning_rate": fitter.LEARNING_RATE,
        "weight_decay": fitter.WEIGHT_DECAY,
        "brier_weight": fitter.BRIER_WEIGHT,
        "conditions": list(fitter.CONDITIONS),
        "archive_sha256": archive_hash["sha256"],
        "task_file_hashes": PREPARED_FILES,
        "integrity": integrity,
        "audio_model_revision": fitter.AUDIO_MODEL_REVISION,
        "audio_weights_sha256": fitter.AUDIO_WEIGHTS_SHA256,
        "text_model_revision": fitter.TEXT_MODEL_REVISION,
        "text_weights_sha256": fitter.TEXT_WEIGHTS_SHA256,
        "encoders_frozen": True,
        "reference_readout_loaded": False,
        "command_argv": sys.argv,
        "source_git_commit": source_commit,
        "source_worktree_status": source_status,
        "smoke_limit": args.smoke_limit,
    }
    config_path = output / "effective-config.json"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    audio_model, processor, text_model, tokenizer, audio_parameters, text_parameters = (
        fitter._load_feature_models(model_dir, device)
    )
    bundle_manifest = model_dir.parent / "bundle-manifest.json"
    bundle_manifest_sha256 = sha256_file(bundle_manifest)
    audio_attention_backend = getattr(
        audio_model.config, "_attn_implementation", "unknown"
    )
    train = _canonical_examples(train_source)
    validation = _canonical_examples(validation_source)
    cap = args.smoke_limit
    print("[features] extracting training Whisper features from pinned archive", flush=True)
    train_audio, train_audio_report = _extract_features(
        archive,
        train_source,
        audio_model.encoder,
        processor,
        device,
        max_examples=cap,
        progress_label="train-audio",
    )
    print("[features] extracting validation Whisper features from pinned archive", flush=True)
    validation_audio, validation_audio_report = _extract_features(
        archive,
        validation_source,
        audio_model.encoder,
        processor,
        device,
        max_examples=cap,
        progress_label="validation-audio",
    )
    encoder_peak_vram_bytes = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )
    fit_train = train if cap is None else train[:cap]
    fit_validation = validation if cap is None else validation[:cap]
    texts = []
    for example in fit_train + fit_validation:
        texts.append(f"Question: {fitter.QUESTION}")
        for condition in fitter.CONDITIONS:
            texts.extend(
                f"Candidate answer: {option}."
                for option in example["options_by_condition"][condition]
            )
    print("[features] encoding unique MiniLM texts", flush=True)
    text_started = time.perf_counter()
    text_features, text_report = fitter._encode_texts(texts, tokenizer, text_model, device)
    text_report["seconds"] = time.perf_counter() - text_started
    if cap is not None:
        smoke_train_audio = {f"{key}.flac": value for key, value in train_audio.items()}
        smoke_validation_audio = {
            f"{key}.flac": value for key, value in validation_audio.items()
        }
        train_rows = fitter._build_rows(
            fit_train, smoke_train_audio, text_features, audio_enabled=True
        )
        validation_rows = fitter._build_rows(
            fit_validation, smoke_validation_audio, text_features, audio_enabled=True
        )
        original_epochs, original_patience = fitter.MAX_EPOCHS, fitter.PATIENCE
        fitter.MAX_EPOCHS, fitter.PATIENCE = 1, 1
        try:
            smoke_fit = fitter._fit_arm(
                "smoke-joint", train_rows, validation_rows, device, output
            )
        finally:
            fitter.MAX_EPOCHS, fitter.PATIENCE = original_epochs, original_patience
        report = {
            "status": "smoke_features_and_readout_fit",
            "archive": archive_hash,
            "integrity": integrity,
            "train_feature_smoke": train_audio_report,
            "validation_feature_smoke": validation_audio_report,
            "text_feature_smoke": text_report,
            "readout_smoke": {
                "trainable_parameters": smoke_fit["trainable_parameters"],
                "best_epoch": smoke_fit["best_epoch"],
                "checkpoint_reload_prediction_parity": smoke_fit[
                    "checkpoint_reload_prediction_parity"
                ],
                "checkpoint_sha256": smoke_fit["best_checkpoint_sha256"],
            },
            "whisper_parameters": audio_parameters,
            "text_encoder_parameters": text_parameters,
            "encoder_peak_vram_bytes": encoder_peak_vram_bytes,
            "readout_peak_vram_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else 0,
        }
        (output / "smoke-report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)
        return
    del audio_model, text_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_audio = {f"{key}.flac": value for key, value in train_audio.items()}
    validation_audio = {f"{key}.flac": value for key, value in validation_audio.items()}
    train_audio_cache = output / "train-audio-features.npz"
    validation_audio_cache = output / "validation-audio-features.npz"
    np.savez_compressed(
        train_audio_cache,
        ids=np.asarray(sorted(train_audio)),
        features=np.stack([train_audio[key] for key in sorted(train_audio)]),
    )
    np.savez_compressed(
        validation_audio_cache,
        ids=np.asarray(sorted(validation_audio)),
        features=np.stack([validation_audio[key] for key in sorted(validation_audio)]),
    )
    text_cache = output / "text-features.npz"
    np.savez_compressed(
        text_cache,
        texts=np.asarray(sorted(text_features)),
        features=np.stack([text_features[key] for key in sorted(text_features)]),
    )
    train_rows = fitter._build_rows(train, train_audio, text_features, audio_enabled=True)
    validation_rows = fitter._build_rows(
        validation, validation_audio, text_features, audio_enabled=True
    )
    train_text_rows = fitter._build_rows(train, train_audio, text_features, audio_enabled=False)
    validation_text_rows = fitter._build_rows(
        validation, validation_audio, text_features, audio_enabled=False
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    evaluation_started = time.perf_counter()
    print("[fit] joint audio+text scorer", flush=True)
    joint = fitter._fit_arm("joint", train_rows, validation_rows, device, output)
    print("[fit] text-only control scorer", flush=True)
    text_only = fitter._fit_arm("text-only", train_text_rows, validation_text_rows, device, output)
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
    speakers_by_group = {
        index: str(row["speaker_id"]) for index, row in enumerate(validation_source)
    }
    speaker_bootstrap = {
        "joint_minus_text_only": {
            condition: _speaker_bootstrap(
                joint["group_metrics"][condition],
                text_only["group_metrics"][condition],
                speakers_by_group,
            )
            for condition in fitter.CONDITIONS
        },
        "joint_minus_zero_audio": {
            condition: _speaker_bootstrap(
                joint["group_metrics"][condition],
                zero_groups[condition],
                speakers_by_group,
            )
            for condition in fitter.CONDITIONS
        },
        "joint_minus_utterance_shuffled_audio": {
            condition: _speaker_bootstrap(
                joint["group_metrics"][condition],
                shuffled_groups[condition],
                speakers_by_group,
            )
            for condition in fitter.CONDITIONS
        },
    }
    evaluation_seconds = time.perf_counter() - evaluation_started
    grouped = {
        "joint": {k: v["metrics"] for k, v in joint["group_metrics"].items()},
        "text_only": {k: v["metrics"] for k, v in text_only["group_metrics"].items()},
        "joint_zero_audio": {k: v["metrics"] for k, v in zero_groups.items()},
        "joint_utterance_shuffled_audio": {
            k: v["metrics"] for k, v in shuffled_groups.items()
        },
    }
    predictions_path = output / "validation-predictions.jsonl"
    fitter._serialize_predictions(
        predictions_path, validation, validation_rows, joint["logits"], "joint"
    )
    fitter._serialize_predictions(
        predictions_path,
        validation,
        validation_text_rows,
        text_only["logits"],
        "text_only",
        append=True,
    )
    fitter._serialize_predictions(
        predictions_path,
        validation,
        validation_text_rows,
        zero_logits,
        "joint_zero_audio",
        append=True,
    )
    fitter._serialize_predictions(
        predictions_path,
        validation,
        shuffled_rows,
        shuffled_logits,
        "joint_utterance_shuffled_audio",
        append=True,
        audio_source_by_filename=shuffle_report["mapping"],
    )
    fits = {"joint": joint, "text_only": text_only}
    report = {
        "status": "complete_path_a_frozen_feature_fit",
        "started_at_utc": started,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "source_git_commit": source_commit,
        "source_worktree_status": source_status,
        "runtime_bundle_manifest_sha256": bundle_manifest_sha256,
        "config_sha256": sha256_file(config_path),
        "archive": archive_hash,
        "task_integrity": integrity,
        "encoders": {
            "audio": {"parameters": audio_parameters, "revision": fitter.AUDIO_MODEL_REVISION,
                      "weights_sha256": fitter.AUDIO_WEIGHTS_SHA256,
                      "frozen": True, "feature_extraction": train_audio_report},
            "text": {"parameters": text_parameters, "revision": fitter.TEXT_MODEL_REVISION,
                     "weights_sha256": fitter.TEXT_WEIGHTS_SHA256,
                     "frozen": True, "feature_extraction": text_report},
        },
        "readout": {
            "trainable_parameters": joint["trainable_parameters"],
            "total_parameters": audio_parameters + text_parameters + joint["trainable_parameters"],
            "selected_joint_epoch": joint["best_epoch"],
            "selected_text_only_epoch": text_only["best_epoch"],
            "joint_checkpoint_sha256": joint["best_checkpoint_sha256"],
            "text_only_checkpoint_sha256": text_only["best_checkpoint_sha256"],
            "selection": "minimum mean validation group NLL; both conditions equally weighted",
            "reload_parity": {
                "joint": joint["checkpoint_reload_prediction_parity"],
                "text_only": text_only["checkpoint_reload_prediction_parity"],
            },
        },
        "validation_metrics": grouped,
        "joint_audio_interventions": {
            "zero_audio_macro_nll": zero_nll,
            "utterance_shuffled_audio_macro_nll": shuffled_nll,
            "speaker_shuffle": shuffle_report,
        },
        "speaker_cluster_paired_bootstrap": speaker_bootstrap,
        "training_history": {name: fit["history"] for name, fit in fits.items()},
        "fit_seconds": {name: fit["fit_seconds"] for name, fit in fits.items()},
        "post_fit_evaluation_seconds": evaluation_seconds,
        "optimizer_updates": {name: fit["optimizer_updates"] for name, fit in fits.items()},
        "training_exposure": {
            name: {
                "epochs_completed": len(fit["history"]),
                "selected_epoch": fit["best_epoch"],
                "unique_train_audio_assets_per_epoch": integrity["train_assets"],
                "condition_rows_per_epoch": integrity["train_examples"] * len(fitter.CONDITIONS),
                "condition_row_exposures_full_run": (
                    len(fit["history"])
                    * integrity["train_examples"]
                    * len(fitter.CONDITIONS)
                ),
                "condition_row_exposures_selected_checkpoint": (
                    fit["best_epoch"]
                    * integrity["train_examples"]
                    * len(fitter.CONDITIONS)
                ),
                "optimizer_updates_full_run": fit["optimizer_updates"],
                "optimizer_updates_selected_checkpoint": next(
                    row["optimizer_updates"]
                    for row in fit["history"]
                    if row["epoch"] == fit["best_epoch"]
                ),
            }
            for name, fit in fits.items()
        },
        "runtime": {
            "python": platform.python_version(), "os": platform.platform(),
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "transformers": importlib.metadata.version("transformers"),
            "pyav": av.__version__, "device": torch.cuda.get_device_name(device)
            if device.type == "cuda" else "CPU",
            "encoder_peak_vram_bytes": encoder_peak_vram_bytes,
            "scorer_peak_vram_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda" else 0,
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory
            if device.type == "cuda" else 0,
            "gpu_free_memory_at_report_bytes": torch.cuda.mem_get_info(device)[0]
            if device.type == "cuda" else 0,
            "disk_free_bytes_at_end": shutil.disk_usage(output).free,
            "attention_backend": audio_attention_backend,
            "model_weights_dtype": "float32; Whisper encoder uses CUDA bfloat16 autocast",
            "wall_seconds": None,
            "cloud_cost_usd": 0,
        },
        "artifact_hashes": {
            "train_audio_features": sha256_file(train_audio_cache),
            "validation_audio_features": sha256_file(validation_audio_cache),
            "text_features": sha256_file(text_cache),
            "joint_checkpoint": sha256_file(joint["best_path"]),
            "text_only_checkpoint": sha256_file(text_only["best_path"]),
            "validation_predictions": sha256_file(predictions_path),
        },
        "limits": [
            "This is read-audiobook exact transcript matching, not conversational audio reasoning.",
            "Validation is exposed development data and is not a sealed audit.",
            "The 95-98% aspiration is not established here or for other modalities.",
            "The encoders plus readout exceed the provisional 200 MB package target.",
        ],
    }
    report["runtime"]["wall_seconds"] = time.perf_counter() - task_started
    (output / "training-history.json").write_text(
        json.dumps(report["training_history"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_path = output / "run-report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(report_path),
                      "validation_metrics": grouped}, indent=2), flush=True)


if __name__ == "__main__":
    main()
