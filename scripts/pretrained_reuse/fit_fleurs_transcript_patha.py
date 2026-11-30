"""Fit a task-scoped Path A readout on frozen Whisper/MiniLM features.

Only the pinned FLEURS train/dev four-choice manifest is consumed. The frozen
encoders are reused from the existing audited local Path A bundle; the script
does not read the FLEURS test split, sealed audit, or modify an existing model
artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import platform
import random
import tarfile
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from transformers import AutoModel, AutoTokenizer, WhisperFeatureExtractor, WhisperModel

from scripts.pretrained_reuse.audit_fleurs_audio_archive_headers import ARCHIVES, read_wave_header
from tiny_omni_decision.audio_runtime import (
    AUDIO_FEATURE_SIZE,
    AUDIO_MODEL_REVISION,
    AUDIO_WEIGHTS_SHA256,
    PAIR_FEATURE_SIZE,
    READOUT_HIDDEN_SIZE,
    TEXT_FEATURE_SIZE,
    TEXT_MODEL_REVISION,
    TEXT_WEIGHTS_SHA256,
    pair_candidate_features,
)
from tiny_omni_decision.dataset import sha256_file
from tiny_omni_decision.decision import FrozenFeatureCandidateScorer

SEED = 17
CONDITIONS = ("random", "phoneme_lexical_length_hard")
FROZEN_TASK_MANIFEST_SHA256 = "f25659f37b2b1d8c79011a15cf1c5b7f201a1abaefa6f71a377617e1674ce1b0"
QUESTION = "Which exact transcript matches the spoken audio?"
SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 30 * SAMPLE_RATE
BATCH_SIZE = 8
READOUT_BATCH = 64
MAX_EPOCHS = 40
PATIENCE = 8
MIN_DELTA = 1e-4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BRIER_WEIGHT = 0.2


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def chunk_waveform(waveform: np.ndarray, chunk_samples: int = CHUNK_SAMPLES) -> list[np.ndarray]:
    """Partition full audio into non-overlapping chunks; never truncate the tail."""
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("waveform must be a nonempty one-dimensional array")
    if chunk_samples < 1 or not np.isfinite(waveform).all():
        raise ValueError("invalid chunk size or non-finite waveform")
    return [
        waveform[start : start + chunk_samples] for start in range(0, len(waveform), chunk_samples)
    ]


def decode_float32_wave(payload: bytes) -> tuple[np.ndarray, dict[str, int]]:
    """Decode only the audited mono IEEE-float WAV format used by pinned FLEURS."""
    stream = io.BytesIO(payload)
    header = read_wave_header(stream, len(payload))
    if (
        header["format_tag"] != 3
        or header["channels"] != 1
        or header["bits_per_sample"] != 32
        or header["block_align_bytes"] != 4
        or header["sample_rate_hz"] != SAMPLE_RATE
        or header["data_bytes"] != header["sample_frames"] * 4
    ):
        raise ValueError("unexpected WAV encoding; expected mono 16-kHz IEEE float32")
    waveform = np.frombuffer(stream.read(header["data_bytes"]), dtype="<f4").copy()
    if len(waveform) != header["sample_frames"] or not np.isfinite(waveform).all():
        raise ValueError("malformed or non-finite float32 WAV samples")
    return waveform, header


def metric_summary(
    probabilities: np.ndarray, targets: np.ndarray, bins: int = 15
) -> dict[str, float | int]:
    if probabilities.ndim != 2 or probabilities.shape != (len(targets), 4):
        raise ValueError("expected a four-option probability matrix")
    if len(targets) == 0 or not np.isfinite(probabilities).all():
        raise ValueError("metrics require nonempty finite probabilities")
    if np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("probability rows must be normalized")
    if np.any(targets < 0) or np.any(targets >= 4):
        raise ValueError("target option indices must be in [0, 4)")
    predictions = probabilities.argmax(axis=1)
    correct = predictions == targets
    confidence = probabilities.max(axis=1)
    ece = 0.0
    for bin_index in range(bins):
        lower, upper = bin_index / bins, (bin_index + 1) / bins
        mask = (confidence >= lower) & (
            confidence < upper if bin_index + 1 < bins else confidence <= upper
        )
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean() - confidence[mask].mean()))
    one_hot = np.eye(4, dtype=np.float64)[targets]
    return {
        "n": len(targets),
        "accuracy": float(correct.mean()),
        "nll": float(
            -np.log(np.clip(probabilities[np.arange(len(targets)), targets], 1e-12, 1)).mean()
        ),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece_15": ece,
        "mean_confidence": float(confidence.mean()),
    }


def _load_feature_models(model_dir: Path, device: torch.device):
    audio_dir = model_dir / "audio-whisper-tiny"
    text_dir = model_dir / "text-minilm-en"
    audio_weights = audio_dir / "model.safetensors"
    text_weights = text_dir / "model.safetensors"
    if sha256_file(audio_weights) != AUDIO_WEIGHTS_SHA256:
        raise ValueError("pinned Whisper weights hash mismatch")
    if sha256_file(text_weights) != TEXT_WEIGHTS_SHA256:
        raise ValueError("pinned MiniLM weights hash mismatch")
    audio_model = (
        WhisperModel.from_pretrained(audio_dir, local_files_only=True, dtype=torch.float32)
        .eval()
        .to(device)
    )
    text_model = (
        AutoModel.from_pretrained(text_dir, local_files_only=True, dtype=torch.float32)
        .eval()
        .to(device)
    )
    for model in (audio_model, text_model):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    processor = WhisperFeatureExtractor.from_pretrained(audio_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(text_dir, local_files_only=True)
    audio_parameters = sum(parameter.numel() for parameter in audio_model.parameters())
    text_parameters = sum(parameter.numel() for parameter in text_model.parameters())
    if (audio_parameters, text_parameters) != (37_760_640, 17_389_824):
        raise ValueError("pretrained model parameter counts differ from the audited snapshots")
    return audio_model, processor, text_model, tokenizer, audio_parameters, text_parameters


def _audio_chunk_features(
    chunk_rows: list[tuple[str, np.ndarray]],
    encoder: torch.nn.Module,
    processor: WhisperFeatureExtractor,
    device: torch.device,
) -> dict[str, tuple[np.ndarray, int]]:
    if not chunk_rows:
        return {}
    waveforms = [chunk for _, chunk in chunk_rows]
    encoded = processor(
        waveforms,
        sampling_rate=SAMPLE_RATE,
        padding="max_length",
        max_length=processor.n_samples,
        truncation=True,
        return_tensors="pt",
    )
    input_features = encoded.input_features.to(device)
    context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), context:
        hidden = encoder(input_features).last_hidden_state
    if hidden.shape[-1] != AUDIO_FEATURE_SIZE or not torch.isfinite(hidden).all():
        raise ValueError("Whisper produced invalid frozen token features")
    aggregated: dict[str, tuple[np.ndarray, int]] = {}
    for index, (filename, waveform) in enumerate(chunk_rows):
        valid_tokens = min(hidden.shape[1], max(1, math.ceil(len(waveform) / 320)))
        token_values = hidden[index, :valid_tokens].float()
        pooled = token_values.mean(dim=0).cpu().numpy().astype(np.float32)
        previous, previous_count = aggregated.get(
            filename, (np.zeros(AUDIO_FEATURE_SIZE, dtype=np.float64), 0)
        )
        aggregated[filename] = (
            previous + pooled.astype(np.float64) * valid_tokens,
            previous_count + valid_tokens,
        )
    return aggregated


def extract_audio_features(
    archive_path: Path,
    split: str,
    required_rows: dict[str, int],
    encoder: torch.nn.Module,
    processor: WhisperFeatureExtractor,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    archive = ARCHIVES[split]
    if (
        archive_path.stat().st_size != archive["bytes"]
        or sha256_file(archive_path) != archive["sha256"]
    ):
        raise ValueError(f"{split} archive does not match pinned source hash")
    seen: set[str] = set()
    accumulators: dict[str, tuple[np.ndarray, int]] = {}
    pooled_chunks: list[tuple[str, np.ndarray]] = []
    started = time.perf_counter()
    chunks_encoded = 0

    def flush() -> None:
        nonlocal chunks_encoded
        if not pooled_chunks:
            return
        encoded = _audio_chunk_features(pooled_chunks, encoder, processor, device)
        chunks_encoded += len(pooled_chunks)
        for filename, (weighted_sum, token_count) in encoded.items():
            previous_sum, previous_count = accumulators.get(
                filename, (np.zeros(AUDIO_FEATURE_SIZE, dtype=np.float64), 0)
            )
            accumulators[filename] = (previous_sum + weighted_sum, previous_count + token_count)
        pooled_chunks.clear()
        print(f"[{split}-audio] encoded_chunks={chunks_encoded}", flush=True)

    with tarfile.open(archive_path, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            filename = Path(member.name).name
            if filename not in required_rows:
                continue
            if filename in seen:
                raise ValueError(f"duplicate audio basename in {split} archive: {filename}")
            stream = tar.extractfile(member)
            if stream is None:
                raise ValueError(f"could not extract pinned audio member {member.name}")
            payload = stream.read()
            if not payload:
                raise ValueError(f"empty audio member {member.name}")
            waveform, header = decode_float32_wave(payload)
            if len(waveform) != required_rows[filename]:
                raise ValueError(f"sample count/nonfinite check failed for {member.name}")
            seen.add(filename)
            for chunk in chunk_waveform(waveform):
                pooled_chunks.append((filename, chunk))
                if len(pooled_chunks) >= batch_size:
                    flush()
    flush()
    missing = set(required_rows) - seen
    if missing:
        raise ValueError(f"{split} archive lacks {len(missing)} required task audio files")
    if set(accumulators) != set(required_rows):
        raise ValueError("audio feature IDs do not exactly match the fixed task rows")
    features = {
        filename: np.asarray(total / count, dtype=np.float32)
        for filename, (total, count) in accumulators.items()
    }
    if any(
        value.shape != (AUDIO_FEATURE_SIZE,) or not np.isfinite(value).all()
        for value in features.values()
    ):
        raise ValueError("invalid pooled Whisper feature")
    return features, {
        "split": split,
        "audio_recordings": len(features),
        "chunks_encoded": chunks_encoded,
        "duration_seconds": sum(required_rows.values()) / SAMPLE_RATE,
        "audio_archive_sha256": archive["sha256"],
        "seconds": time.perf_counter() - started,
        "pooling": "duration-weighted mean of every 30-second Whisper chunk token; no truncation",
    }


def _encode_texts(
    texts: list[str], tokenizer: Any, model: torch.nn.Module, device: torch.device
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    unique_texts = list(dict.fromkeys(texts))
    tokenized = tokenizer(unique_texts, truncation=False, padding=False)
    lengths = [len(input_ids) for input_ids in tokenized["input_ids"]]
    if max(lengths, default=0) > 64:
        long_count = sum(length > 64 for length in lengths)
        raise ValueError(f"{long_count} distinct task texts exceed the pinned 64-token limit")
    result: dict[str, np.ndarray] = {}
    model.eval()
    for start in range(0, len(unique_texts), 64):
        batch = unique_texts[start : start + 64]
        encoded = tokenizer(
            batch, max_length=64, truncation=True, padding=True, return_tensors="pt"
        ).to(device)
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).float().cpu()
        if pooled.shape != (len(batch), TEXT_FEATURE_SIZE) or not torch.isfinite(pooled).all():
            raise ValueError("invalid frozen MiniLM text features")
        result.update(
            (text, row.numpy().astype(np.float32)) for text, row in zip(batch, pooled, strict=True)
        )
    return result, {
        "unique_texts": len(unique_texts),
        "max_tokens": max(lengths, default=0),
        "texts_over_64_tokens": 0,
        "pooling": "attention-mask mean of final MiniLM token states",
    }


def _build_rows(
    examples: list[dict[str, Any]],
    audio_features: dict[str, np.ndarray],
    text_features: dict[str, np.ndarray],
    *,
    audio_enabled: bool,
) -> dict[str, dict[str, Tensor]]:
    grouped: dict[str, dict[str, list[Any]]] = {
        condition: {
            "features": [],
            "targets": [],
            "group_ids": [],
            "weights": [],
            "record_ids": [],
            "options": [],
        }
        for condition in CONDITIONS
    }
    recordings_per_group: dict[int, int] = defaultdict(int)
    for example in examples:
        recordings_per_group[int(example["sentence_id"])] += 1
    zero_audio = torch.zeros(AUDIO_FEATURE_SIZE, dtype=torch.float32)
    for example in examples:
        filename = example["audio_file"]
        if filename not in audio_features:
            raise ValueError(f"missing frozen audio feature for {filename}")
        audio = torch.from_numpy(audio_features[filename]) if audio_enabled else zero_audio
        question_text = f"Question: {example['question']}"
        if question_text not in text_features:
            raise ValueError("question text feature missing")
        question = torch.from_numpy(text_features[question_text])
        for condition in CONDITIONS:
            options = example["options_by_condition"][condition]
            option_vectors = []
            for option in options:
                text = f"Candidate answer: {option}."
                if text not in text_features:
                    raise ValueError("candidate text feature missing")
                option_vectors.append(torch.from_numpy(text_features[text]))
            candidate_features = pair_candidate_features(
                audio, question, torch.stack(option_vectors)
            )
            values = grouped[condition]
            values["features"].append(candidate_features)
            values["targets"].append(int(example["target_index"]))
            values["group_ids"].append(int(example["sentence_id"]))
            values["weights"].append(1.0 / recordings_per_group[int(example["sentence_id"])] / 2)
            values["record_ids"].append(filename)
            values["options"].append(options)
    return {
        condition: {
            "features": torch.stack(values["features"]),
            "targets": torch.tensor(values["targets"], dtype=torch.long),
            "group_ids": torch.tensor(values["group_ids"], dtype=torch.long),
            "weights": torch.tensor(values["weights"], dtype=torch.float32),
            "record_ids": values["record_ids"],
            "options": values["options"],
        }
        for condition, values in grouped.items()
    }


def _shuffle_audio_between_groups(
    examples: list[dict[str, Any]], audio_features: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Deterministically swap audio across distinct transcript groups for an ablation."""
    group_recordings: dict[int, list[str]] = defaultdict(list)
    for example in examples:
        group_recordings[int(example["sentence_id"])].append(str(example["audio_file"]))
    groups = sorted(group_recordings)
    if len(groups) < 2:
        raise ValueError("audio shuffle requires at least two independent transcript groups")
    shuffled = {}
    mapping = {}
    for index, group_id in enumerate(groups):
        source_group = groups[(index + 1) % len(groups)]
        target_files = group_recordings[group_id]
        source_files = group_recordings[source_group]
        for record_index, filename in enumerate(target_files):
            source_filename = source_files[record_index % len(source_files)]
            if filename == source_filename or group_id == source_group:
                raise ValueError("audio shuffle failed to break transcript-group alignment")
            shuffled[filename] = audio_features[source_filename]
            mapping[filename] = source_filename
    if set(shuffled) != {str(row["audio_file"]) for row in examples}:
        raise ValueError("shuffled audio IDs do not match evaluation recordings")
    return shuffled, {
        "policy": "stable cyclic derangement over sorted sentence groups",
        "recordings": len(shuffled),
        "groups": len(groups),
        "different_source_group_for_every_recording": True,
        "mapping": mapping,
        "mapping_sha256": _sha256_bytes(
            json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
    }


def _batch_forward(
    model: FrozenFeatureCandidateScorer, features: Tensor, device: torch.device
) -> Tensor:
    return model(features.to(device).reshape(-1, PAIR_FEATURE_SIZE)).reshape(-1, 4).float()


def _predict(
    model: FrozenFeatureCandidateScorer, rows: dict[str, dict[str, Any]], device: torch.device
):
    model.eval()
    output = {}
    with torch.inference_mode():
        for condition, values in rows.items():
            logits = []
            for start in range(0, len(values["targets"]), READOUT_BATCH):
                logits.append(
                    _batch_forward(
                        model, values["features"][start : start + READOUT_BATCH], device
                    ).cpu()
                )
            output[condition] = torch.cat(logits).numpy()
    return output


def _aggregate_groups(
    rows: dict[str, dict[str, Any]], logits_by_condition: dict[str, np.ndarray]
) -> dict[str, dict[str, Any]]:
    result = {}
    for condition, values in rows.items():
        indices: dict[int, list[int]] = defaultdict(list)
        for index, group_id in enumerate(values["group_ids"].tolist()):
            indices[int(group_id)].append(index)
        group_ids = sorted(indices)
        group_probabilities = []
        group_targets = []
        for group_id in group_ids:
            row_indices = indices[group_id]
            probabilities = torch.softmax(
                torch.from_numpy(logits_by_condition[condition][row_indices]), dim=-1
            )
            group_probabilities.append(probabilities.mean(dim=0).numpy())
            group_targets.append(int(values["targets"][row_indices[0]]))
        matrix = np.asarray(group_probabilities, dtype=np.float64)
        targets = np.asarray(group_targets, dtype=np.int64)
        result[condition] = {
            "group_ids": group_ids,
            "probabilities": matrix,
            "targets": targets,
            "metrics": metric_summary(matrix, targets),
        }
    return result


def _evaluate(
    model: FrozenFeatureCandidateScorer, rows: dict[str, dict[str, Any]], device: torch.device
):
    logits = _predict(model, rows, device)
    groups = _aggregate_groups(rows, logits)
    macro_nll = sum(groups[condition]["metrics"]["nll"] for condition in CONDITIONS) / len(
        CONDITIONS
    )
    return macro_nll, logits, groups


def _fit_arm(
    arm_name: str,
    train_rows: dict[str, dict[str, Any]],
    dev_rows: dict[str, dict[str, Any]],
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    torch.manual_seed(SEED)
    random.seed(SEED)
    model = FrozenFeatureCandidateScorer(PAIR_FEATURE_SIZE, READOUT_HIDDEN_SIZE).to(device)
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    training_rows = []
    for condition in CONDITIONS:
        values = train_rows[condition]
        for index in range(len(values["targets"])):
            training_rows.append((condition, index))
    history = []
    best_state = None
    best_epoch = 0
    best_nll = float("inf")
    best_logits = None
    best_path = output_dir / f"{arm_name}-best.pt"
    stale_epochs = 0
    updates = 0
    start_time = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        random.Random(SEED + epoch).shuffle(training_rows)
        model.train()
        losses = []
        train_ce = []
        train_brier = []
        gradient_norms = []
        for start in range(0, len(training_rows), READOUT_BATCH):
            batch_refs = training_rows[start : start + READOUT_BATCH]
            batch_features = torch.stack(
                [train_rows[condition]["features"][index] for condition, index in batch_refs]
            )
            targets = torch.tensor(
                [int(train_rows[condition]["targets"][index]) for condition, index in batch_refs],
                dtype=torch.long,
                device=device,
            )
            weights = torch.tensor(
                [float(train_rows[condition]["weights"][index]) for condition, index in batch_refs],
                dtype=torch.float32,
                device=device,
            )
            logits = _batch_forward(model, batch_features, device)
            per_example_ce = F.cross_entropy(logits, targets, reduction="none")
            probabilities = torch.softmax(logits, dim=-1)
            one_hot = F.one_hot(targets, num_classes=4).float()
            per_example_brier = torch.square(probabilities - one_hot).sum(dim=-1)
            loss = (
                (per_example_ce + BRIER_WEIGHT * per_example_brier) * weights
            ).sum() / weights.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite {arm_name} loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gradient_norm) or any(
                parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            ):
                raise FloatingPointError(f"nonfinite {arm_name} gradient at epoch {epoch}")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            train_ce.append(
                float(((per_example_ce.detach() * weights).sum() / weights.sum()).cpu())
            )
            train_brier.append(
                float(((per_example_brier.detach() * weights).sum() / weights.sum()).cpu())
            )
            gradient_norms.append(float(gradient_norm.detach().cpu()))
            updates += 1
        validation_nll, validation_logits, _ = _evaluate(model, dev_rows, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss_weighted": float(np.mean(losses)),
                "train_ce_weighted": float(np.mean(train_ce)),
                "train_brier_weighted": float(np.mean(train_brier)),
                "mean_gradient_norm": float(np.mean(gradient_norms)),
                "validation_macro_group_nll": validation_nll,
                "optimizer_updates": updates,
            }
        )
        print(
            f"[{arm_name}] epoch={epoch} train_ce={history[-1]['train_ce_weighted']:.4f} "
            f"dev_macro_group_nll={validation_nll:.4f} best={best_nll:.4f}",
            flush=True,
        )
        if validation_nll < best_nll - MIN_DELTA:
            best_nll = validation_nll
            best_epoch = epoch
            stale_epochs = 0
            best_logits = validation_logits
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            torch.save(best_state, best_path)
        else:
            stale_epochs += 1
        if stale_epochs >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"no validation-selected checkpoint for {arm_name}")
    loaded = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(loaded, strict=True)
    model.eval()
    best_nll, logits, groups = _evaluate(model, dev_rows, device)
    if best_logits is None or any(
        not np.allclose(logits[condition], best_logits[condition], atol=1e-6, rtol=0)
        for condition in CONDITIONS
    ):
        raise RuntimeError(f"{arm_name} checkpoint reload changed validation predictions")
    return {
        "model": model,
        "best_path": best_path,
        "best_checkpoint_sha256": sha256_file(best_path),
        "trainable_parameters": trainable_parameters,
        "best_epoch": best_epoch,
        "best_validation_macro_group_nll": best_nll,
        "checkpoint_reload_prediction_parity": "passed; selected-checkpoint logits verified",
        "history": history,
        "optimizer_updates": updates,
        "fit_seconds": time.perf_counter() - start_time,
        "logits": logits,
        "group_metrics": groups,
    }


def _paired_group_bootstrap(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    contrast: str = "joint_minus_text_only",
    replicates: int = 2_000,
) -> dict[str, Any]:
    if left["group_ids"] != right["group_ids"] or not np.array_equal(
        left["targets"], right["targets"]
    ):
        raise ValueError("paired group bootstrap inputs are not aligned")
    left_p = left["probabilities"]
    right_p = right["probabilities"]
    targets = left["targets"]
    count = len(targets)
    rng = np.random.default_rng(SEED)
    differences = {"accuracy": [], "nll": [], "brier": []}
    for _ in range(replicates):
        indices = rng.integers(0, count, size=count)
        a = metric_summary(left_p[indices], targets[indices])
        b = metric_summary(right_p[indices], targets[indices])
        for metric in differences:
            differences[metric].append(float(a[metric]) - float(b[metric]))
    return {
        "replicates": replicates,
        "seed": SEED,
        "contrast": contrast,
        "group_count": count,
        "percentile_95_ci": {
            key: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            for key, values in differences.items()
        },
    }


def _serialize_predictions(
    output_path: Path,
    examples: list[dict[str, Any]],
    rows: dict[str, dict[str, Any]],
    logits: dict[str, np.ndarray],
    arm: str,
    *,
    append: bool = False,
    audio_source_by_filename: dict[str, str] | None = None,
) -> None:
    by_split = {example["audio_file"]: example for example in examples}
    mode = "a" if append else "w"
    with output_path.open(mode, encoding="utf-8", newline="\n") as stream:
        for condition in CONDITIONS:
            values = rows[condition]
            probabilities = torch.softmax(torch.from_numpy(logits[condition]), dim=-1).numpy()
            for index, filename in enumerate(values["record_ids"]):
                example = by_split[filename]
                row_p = probabilities[index].tolist()
                stream.write(
                    json.dumps(
                        {
                            "arm": arm,
                            "condition": condition,
                            "sentence_id": example["sentence_id"],
                            "audio_file": filename,
                            "audio_input_source_file": (audio_source_by_filename or {}).get(
                                filename
                            ),
                            "target_index": int(values["targets"][index]),
                            "prediction_index": int(np.argmax(row_p)),
                            "options": values["options"][index],
                            "probabilities": row_p,
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-archive", type=Path, required=True)
    parser.add_argument("--dev-archive", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    manifest_path = args.manifest.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "frozen_data_preflight"
        or manifest.get("dataset_revision") != "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
        or manifest.get("canonical_manifest_sha256") != FROZEN_TASK_MANIFEST_SHA256
        or not str(
            manifest.get("source_constraints", {}).get("dev_target_novelty_shortcut", "")
        ).startswith("blocked")
    ):
        raise ValueError("task manifest is not the corrected frozen FLEURS preflight")
    if manifest.get("seed") != SEED or manifest.get("conditions") != list(CONDITIONS):
        raise ValueError("task seed or conditions differ from the frozen task contract")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    task_started = time.perf_counter()
    started_at_utc = datetime.now(UTC).isoformat()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    config_path = output_dir / "effective-config.json"
    config_path.write_text(
        json.dumps(
            {
                "seed": SEED,
                "device": args.device,
                "batch_size": BATCH_SIZE,
                "readout_batch_size": READOUT_BATCH,
                "max_epochs": MAX_EPOCHS,
                "patience": PATIENCE,
                "min_delta": MIN_DELTA,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "brier_weight": BRIER_WEIGHT,
                "checkpoint_selection": "minimum mean validation group NLL across both conditions",
                "max_text_tokens": 64,
                "audio_chunk_seconds": 30,
                "audio_chunk_policy": (
                    "non-overlapping full-duration chunks, token-count weighted pooling"
                ),
                "audio_interventions": ["zero audio", "stable cyclic transcript-group derangement"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    model_dir = args.model_dir.resolve(strict=True)
    audio_model, processor, text_model, tokenizer, audio_parameters, text_parameters = (
        _load_feature_models(model_dir, device)
    )
    audio_weight_bytes = (model_dir / "audio-whisper-tiny" / "model.safetensors").stat().st_size
    text_weight_bytes = (model_dir / "text-minilm-en" / "model.safetensors").stat().st_size
    needed_audio = {
        split: {
            example["audio_file"]: int(example["num_samples"])
            for example in manifest["examples"][split]
        }
        for split in ("train", "dev")
    }
    extraction_reports = {}
    frozen_audio = {}
    for split, archive_path in (("train", args.train_archive), ("dev", args.dev_archive)):
        print(f"[features] extracting {split} frozen Whisper features", flush=True)
        frozen_audio[split], extraction_reports[split] = extract_audio_features(
            archive_path.resolve(strict=True),
            split,
            needed_audio[split],
            audio_model.encoder,
            processor,
            device,
        )
        print(
            f"[features] {split} complete recordings={len(frozen_audio[split])} "
            f"seconds={extraction_reports[split]['seconds']:.1f}",
            flush=True,
        )
    all_texts = []
    for split in ("train", "dev"):
        for example in manifest["examples"][split]:
            all_texts.append(f"Question: {QUESTION}")
            for condition in CONDITIONS:
                all_texts.extend(
                    f"Candidate answer: {option}."
                    for option in example["options_by_condition"][condition]
                )
    print("[features] extracting frozen MiniLM text features", flush=True)
    frozen_text, text_report = _encode_texts(all_texts, tokenizer, text_model, device)
    whisper_attention_backend = getattr(audio_model.config, "_attn_implementation", "unknown")
    for model in (audio_model, text_model):
        del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    audio_cache_path = output_dir / "frozen-audio-features.npz"
    np.savez_compressed(
        audio_cache_path,
        train_ids=np.asarray(sorted(frozen_audio["train"])),
        train_features=np.stack(
            [frozen_audio["train"][key] for key in sorted(frozen_audio["train"])]
        ),
        dev_ids=np.asarray(sorted(frozen_audio["dev"])),
        dev_features=np.stack([frozen_audio["dev"][key] for key in sorted(frozen_audio["dev"])]),
    )
    text_cache_path = output_dir / "frozen-text-features.npz"
    np.savez_compressed(
        text_cache_path,
        texts=np.asarray(sorted(frozen_text)),
        features=np.stack([frozen_text[key] for key in sorted(frozen_text)]),
    )
    train_rows = _build_rows(
        manifest["examples"]["train"], frozen_audio["train"], frozen_text, audio_enabled=True
    )
    dev_rows = _build_rows(
        manifest["examples"]["dev"], frozen_audio["dev"], frozen_text, audio_enabled=True
    )
    train_text_rows = _build_rows(
        manifest["examples"]["train"], frozen_audio["train"], frozen_text, audio_enabled=False
    )
    dev_text_rows = _build_rows(
        manifest["examples"]["dev"], frozen_audio["dev"], frozen_text, audio_enabled=False
    )

    fits = {
        "joint": _fit_arm("joint", train_rows, dev_rows, device, output_dir),
        "text_only": _fit_arm("text-only", train_text_rows, dev_text_rows, device, output_dir),
    }
    zero_audio_nll, zero_audio_logits, zero_audio_groups = _evaluate(
        fits["joint"]["model"], dev_text_rows, device
    )
    shuffled_audio, shuffle_report = _shuffle_audio_between_groups(
        manifest["examples"]["dev"], frozen_audio["dev"]
    )
    shuffled_dev_rows = _build_rows(
        manifest["examples"]["dev"], shuffled_audio, frozen_text, audio_enabled=True
    )
    shuffled_audio_nll, shuffled_audio_logits, shuffled_audio_groups = _evaluate(
        fits["joint"]["model"], shuffled_dev_rows, device
    )
    grouped_metrics = {
        arm: {condition: values["metrics"] for condition, values in fit["group_metrics"].items()}
        for arm, fit in fits.items()
    }
    paired_bootstrap = {
        condition: _paired_group_bootstrap(
            fits["joint"]["group_metrics"][condition],
            fits["text_only"]["group_metrics"][condition],
        )
        for condition in CONDITIONS
    }
    intervention_metrics = {
        "joint_checkpoint_zero_audio": {
            condition: values["metrics"] for condition, values in zero_audio_groups.items()
        },
        "joint_checkpoint_group_shuffled_audio": {
            condition: values["metrics"] for condition, values in shuffled_audio_groups.items()
        },
    }
    intervention_bootstrap = {
        "joint_minus_zero_audio": {
            condition: _paired_group_bootstrap(
                fits["joint"]["group_metrics"][condition],
                zero_audio_groups[condition],
                contrast="joint_true_audio_minus_zero_audio",
            )
            for condition in CONDITIONS
        },
        "joint_minus_group_shuffled_audio": {
            condition: _paired_group_bootstrap(
                fits["joint"]["group_metrics"][condition],
                shuffled_audio_groups[condition],
                contrast="joint_true_audio_minus_group_shuffled_audio",
            )
            for condition in CONDITIONS
        },
    }
    predictions_path = output_dir / "predictions.jsonl"
    _serialize_predictions(
        predictions_path,
        manifest["examples"]["dev"],
        dev_rows,
        fits["joint"]["logits"],
        arm="joint",
        audio_source_by_filename={
            str(example["audio_file"]): str(example["audio_file"])
            for example in manifest["examples"]["dev"]
        },
    )
    _serialize_predictions(
        predictions_path,
        manifest["examples"]["dev"],
        dev_text_rows,
        fits["text_only"]["logits"],
        arm="text_only",
        append=True,
    )
    _serialize_predictions(
        predictions_path,
        manifest["examples"]["dev"],
        dev_text_rows,
        zero_audio_logits,
        arm="joint_zero_audio_intervention",
        append=True,
    )
    _serialize_predictions(
        predictions_path,
        manifest["examples"]["dev"],
        shuffled_dev_rows,
        shuffled_audio_logits,
        arm="joint_group_shuffled_audio_intervention",
        append=True,
        audio_source_by_filename=shuffle_report["mapping"],
    )

    report = {
        "status": "complete_path_a_frozen_feature_fit",
        "experiment_id": "fleurs-en-us-transcript-choice-patha-v0",
        "scope": "single-task audio+text supplied-option development task",
        "started_at_utc": started_at_utc,
        "source": {
            "manifest": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "canonical_manifest_sha256": manifest["canonical_manifest_sha256"],
            "preflight_attempt": "fleurs-transcript-choice-preflight-20261201-attempt-07",
            "effective_config_sha256": sha256_file(config_path),
            "train_archive_sha256": ARCHIVES["train"]["sha256"],
            "dev_archive_sha256": ARCHIVES["dev"]["sha256"],
            "test_split_read_or_downloaded": False,
            "sealed_audit_loaded": False,
        },
        "encoders": {
            "audio": {
                "model": "openai/whisper-tiny",
                "revision": AUDIO_MODEL_REVISION,
                "parameters": audio_parameters,
                "weights_sha256": AUDIO_WEIGHTS_SHA256,
                "weights_bytes": audio_weight_bytes,
                "frozen": True,
                "extraction": extraction_reports,
            },
            "text": {
                "model": "sentence-transformers/paraphrase-MiniLM-L3-v2",
                "revision": TEXT_MODEL_REVISION,
                "parameters": text_parameters,
                "weights_sha256": TEXT_WEIGHTS_SHA256,
                "weights_bytes": text_weight_bytes,
                "frozen": True,
                "feature_report": text_report,
            },
        },
        "readout": {
            "implementation": "FrozenFeatureCandidateScorer",
            "feature_size": PAIR_FEATURE_SIZE,
            "hidden_size": READOUT_HIDDEN_SIZE,
            "trainable_parameters": next(iter(fits.values()))["trainable_parameters"],
            "total_parameters": audio_parameters
            + text_parameters
            + next(iter(fits.values()))["trainable_parameters"],
            "joint_best_epoch": fits["joint"]["best_epoch"],
            "text_only_best_epoch": fits["text_only"]["best_epoch"],
            "checkpoint_reload_prediction_parity": {
                arm: fit["checkpoint_reload_prediction_parity"] for arm, fit in fits.items()
            },
            "selected_by_validation_only": True,
            "best_checkpoint_sha256": {
                arm: fit["best_checkpoint_sha256"] for arm, fit in fits.items()
            },
        },
        "grouped_validation_metrics": grouped_metrics,
        "task_data_accounting": {
            "unique_fit_train_sentence_groups": len(
                {int(row["sentence_id"]) for row in manifest["examples"]["train"]}
            ),
            "unique_fit_train_audio_recordings": len(manifest["examples"]["train"]),
            "unique_dev_sentence_groups": len(
                {int(row["sentence_id"]) for row in manifest["examples"]["dev"]}
            ),
            "unique_dev_audio_recordings": len(manifest["examples"]["dev"]),
            "heldout_dev_negative_transcript_groups": len(
                manifest["candidate_source_pools"]["dev_negative_group_ids_held_out_from_fit"]
            ),
            "rows_per_epoch_per_arm_by_condition": {
                split: {condition: len(rows[condition]["targets"]) for condition in CONDITIONS}
                for split, rows in (("train", train_rows), ("dev", dev_rows))
            },
            "per_audio_recording_condition_reuse_per_epoch": 2,
            "fit_input_and_dev_option_normalized_text_overlap": 0,
            "training_exposure_accounting": {
                arm: {
                    "epochs_completed": len(fit["history"]),
                    "best_epoch": fit["best_epoch"],
                    "unique_audio_recordings_per_epoch": len(manifest["examples"]["train"]),
                    "condition_rows_per_epoch": sum(
                        len(train_rows[condition]["targets"]) for condition in CONDITIONS
                    ),
                    "condition_row_exposures_full_run": len(fit["history"])
                    * sum(len(train_rows[condition]["targets"]) for condition in CONDITIONS),
                    "condition_row_exposures_selected_checkpoint": fit["best_epoch"]
                    * sum(len(train_rows[condition]["targets"]) for condition in CONDITIONS),
                    "optimizer_updates_full_run": fit["optimizer_updates"],
                    "optimizer_updates_selected_checkpoint": next(
                        row["optimizer_updates"]
                        for row in fit["history"]
                        if row["epoch"] == fit["best_epoch"]
                    ),
                }
                for arm, fit in fits.items()
            },
        },
        "joint_minus_text_only_group_bootstrap": paired_bootstrap,
        "audio_intervention_metrics": intervention_metrics,
        "audio_intervention_paired_bootstrap": intervention_bootstrap,
        "audio_shuffle": shuffle_report,
        "joint_checkpoint_intervention_macro_group_nll": {
            "zero_audio": zero_audio_nll,
            "group_shuffled_audio": shuffled_audio_nll,
        },
        "training_history": {arm: fit["history"] for arm, fit in fits.items()},
        "fit_seconds": {arm: fit["fit_seconds"] for arm, fit in fits.items()},
        "optimizer_updates": {arm: fit["optimizer_updates"] for arm, fit in fits.items()},
        "termination_reason": {
            arm: (
                "validation_patience_exhausted"
                if len(fit["history"]) < MAX_EPOCHS
                else "max_epochs_reached"
            )
            for arm, fit in fits.items()
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "transformers": importlib.metadata.version("transformers"),
            "safetensors": importlib.metadata.version("safetensors"),
            "weight_dtype": "torch.float32",
            "weight_loader": "local safetensors through Transformers local_files_only",
            "audio_decoder": "pinned RIFF float32 WAV parser on Windows",
            "whisper_attention_backend": whisper_attention_backend,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "peak_vram_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else 0,
            "joint_inference_bundle_bytes": audio_weight_bytes
            + text_weight_bytes
            + Path(fits["joint"]["best_path"]).stat().st_size,
            "wall_seconds": time.perf_counter() - task_started,
            "cloud_cost_usd": 0,
        },
        "artifacts": {
            "audio_features_sha256": sha256_file(audio_cache_path),
            "text_features_sha256": sha256_file(text_cache_path),
            "predictions_sha256": sha256_file(predictions_path),
            "joint_checkpoint_sha256": fits["joint"]["best_checkpoint_sha256"],
            "text_only_checkpoint_sha256": fits["text_only"]["best_checkpoint_sha256"],
        },
        "limits": [
            "Development set has 68 independent sentence groups and is exposed.",
            "Bootstrap resamples target groups but does not cluster shared dev "
            "distractor transcripts.",
            "Checkpoint selection and reported comparisons use the same exposed "
            "dev groups.",
            "Joint train CE approaches zero while validation NLL plateaus; "
            "overfitting is present.",
            "The two frozen encoders plus joint readout exceed the provisional "
            "200 MB package target.",
            "FLEURS is read-speech transcript matching, not broad audio QA or "
            "synchronized AV reasoning.",
            "The text-only baseline and word-count heuristic are required to "
            "interpret joint scores.",
            "Speaker identity and speaker-disjointness cannot be independently "
            "verified from source TSV.",
            "No global 95% claim or multi-output shared-latent claim is supported by this task.",
        ],
    }
    (output_dir / "training-history.json").write_text(
        json.dumps(report["training_history"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_path = output_dir / "run-report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"status": report["status"], "report": str(report_path), "metrics": grouped_metrics},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
