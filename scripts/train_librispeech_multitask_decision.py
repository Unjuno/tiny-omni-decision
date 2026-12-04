"""Compare pooled Path A, cross-attention, and an auxiliary phoneme objective."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import random
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer, WhisperFeatureExtractor, WhisperModel

from tiny_omni_decision.audio_hard_negatives import CMU_PHONE_TO_ID, encode_cmu_phonemes
from tiny_omni_decision.librispeech_splits import validate_librispeech_training_source
from tiny_omni_decision.multitask_audio import SharedAudioTextDecision, multitask_audio_loss

PHONE_TO_ID = CMU_PHONE_TO_ID
PHONE_CLASSES = len(PHONE_TO_ID) + 1
AUDIO_REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
TEXT_REVISION = "4ca70771034acceecb2e72475f72050fcdde4ddc"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--audio-model", type=Path, required=True)
    parser.add_argument("--text-model", type=Path, required=True)
    parser.add_argument("--audio-revision", default=AUDIO_REVISION)
    parser.add_argument("--text-revision", default=TEXT_REVISION)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--phoneme-weight", type=float, default=0.2)
    parser.add_argument("--frozen-feature-source", type=Path)
    parser.add_argument("--evaluate-reference-checkpoints", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _token_lengths(tokenizer: Any, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    texts = sorted(
        {
            option
            for row in rows
            for options in row["options_by_condition"].values()
            for option in options
        }
    )
    lengths = {}
    for start in range(0, len(texts), 256):
        batch = texts[start : start + 256]
        encoded = tokenizer(
            [f"Candidate answer: {text}." for text in batch],
            truncation=False,
            padding=False,
        )
        lengths.update(
            (text, len(ids)) for text, ids in zip(batch, encoded["input_ids"], strict=True)
        )
    kept = [
        row
        for row in rows
        if all(
            lengths[option] <= 64
            for options in row["options_by_condition"].values()
            for option in options
        )
    ]
    return kept, len(rows) - len(kept)


def _extract_audio_features(
    rows: list[dict[str, Any]], corpus_root: Path, model_path: Path, device: torch.device
) -> tuple[dict[str, Tensor], dict[str, int], float, int]:
    model = WhisperModel.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.float32
    ).eval().to(device)
    encoder = model.encoder
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    processor = WhisperFeatureExtractor.from_pretrained(model_path, local_files_only=True)
    cache: dict[str, Tensor] = {}
    sample_lengths: dict[str, int] = {}
    started = time.perf_counter()
    for start in range(0, len(rows), 4):
        batch = rows[start : start + 4]
        waveforms = []
        for row in batch:
            path = (corpus_root / row["media_path"]).resolve()
            if not path.is_relative_to(corpus_root.resolve()) or not path.is_file():
                raise FileNotFoundError(f"missing or escaped audio asset: {path}")
            with av.open(str(path)) as container:
                stream = container.streams.audio[0]
                resampler = av.AudioResampler(format="flt", layout="mono", rate=16_000)
                chunks = []
                for frame in container.decode(stream):
                    chunks.extend(resampler.resample(frame))
                chunks.extend(resampler.resample(None))
                waveform = np.concatenate([chunk.to_ndarray().reshape(-1) for chunk in chunks])
                sample_rate = stream.codec_context.sample_rate
            if sample_rate != 16_000 or waveform.ndim != 1 or len(waveform) == 0:
                raise ValueError(
                    f"invalid audio asset {path}: rate={sample_rate}, shape={waveform.shape}"
                )
            if len(waveform) > processor.n_samples:
                raise ValueError(f"audio clip exceeds the pinned Whisper 30s input window: {path}")
            waveforms.append(waveform)
            sample_lengths[str(row["sample_id"])] = len(waveform)
        inputs = processor(
            waveforms,
            sampling_rate=16_000,
            padding="max_length",
            max_length=processor.n_samples,
            truncation=True,
            return_tensors="pt",
        ).input_features.to(device)
        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden = encoder(inputs).last_hidden_state
            else:
                hidden = encoder(inputs).last_hidden_state
        if not torch.isfinite(hidden).all():
            raise FloatingPointError("frozen Whisper encoder produced non-finite features")
        for index, row in enumerate(batch):
            sample_id = str(row["sample_id"])
            tokens = min(hidden.shape[1], max(1, math.ceil(sample_lengths[sample_id] / 320)))
            cache[sample_id] = hidden[index, :tokens].detach().to("cpu", dtype=torch.float16)
        if start and start % 512 == 0:
            print(f"audio features {min(start + 4, len(rows))}/{len(rows)}", flush=True)
    elapsed = time.perf_counter() - started
    del model, encoder, processor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache, sample_lengths, elapsed, parameter_count


def _extract_text_features(
    texts: list[str], model_path: Path, device: torch.device
) -> tuple[dict[str, Tensor], float, int]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    cache: dict[str, Tensor] = {}
    started = time.perf_counter()
    for start in range(0, len(texts), 64):
        current = texts[start : start + 64]
        encoded = tokenizer(
            [f"Candidate answer: {text}." for text in current],
            max_length=64,
            truncation=False,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
        if not torch.isfinite(hidden).all():
            raise FloatingPointError("frozen MiniLM encoder produced non-finite features")
        for index, text in enumerate(current):
            length = int(encoded["attention_mask"][index].sum())
            cache[text] = hidden[index, :length].detach().to("cpu", dtype=torch.float16)
        if start and start % 4096 == 0:
            print(f"text features {min(start + 64, len(texts))}/{len(texts)}", flush=True)
    elapsed = time.perf_counter() - started
    del model, tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache, elapsed, parameter_count


def _ordered_strings_sha256(values: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


def _load_frozen_feature_source(
    source_dir: Path,
    *,
    dataset_manifest_sha256: str,
    train_sha256: str,
    validation_sha256: str,
    audio_model: Path,
    text_model: Path,
    audio_ids: set[str],
    candidate_texts: set[str],
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Any]]:
    """Load only a content- and revision-matched frozen feature cache."""
    metadata_path = source_dir / "feature-extraction.json"
    provenance_path = source_dir / "feature-cache-provenance.json"
    cache_path = source_dir / "frozen-features.pt"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    expected = {
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "train_jsonl_sha256": train_sha256,
        "validation_jsonl_sha256": validation_sha256,
        "audio_revision": AUDIO_REVISION,
        "text_revision": TEXT_REVISION,
        "audio_weights_sha256": _sha256_file(audio_model / "model.safetensors"),
        "text_weights_sha256": _sha256_file(text_model / "model.safetensors"),
        "audio_id_set_sha256": _ordered_strings_sha256(audio_ids),
        "candidate_text_set_sha256": _ordered_strings_sha256(candidate_texts),
    }
    mismatches = [key for key, value in expected.items() if provenance.get(key) != value]
    if mismatches:
        raise ValueError(f"frozen feature provenance mismatch: {', '.join(mismatches)}")
    cache_sha256 = _sha256_file(cache_path)
    if cache_sha256 != metadata.get("cache_sha256"):
        raise ValueError("frozen feature cache SHA-256 mismatch")
    if cache_path.stat().st_size != metadata.get("cache_bytes"):
        raise ValueError("frozen feature cache byte length mismatch")
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    if not isinstance(cache, dict) or set(cache) != {"audio", "text"}:
        raise ValueError("frozen feature cache has an unexpected structure")
    audio_cache, text_cache = cache["audio"], cache["text"]
    if set(audio_cache) != audio_ids or set(text_cache) != candidate_texts:
        raise ValueError("frozen feature cache keys do not match the current dataset")
    if metadata.get("unique_audio_assets") != len(audio_ids):
        raise ValueError("frozen feature metadata has an unexpected audio count")
    if metadata.get("unique_option_texts") != len(candidate_texts):
        raise ValueError("frozen feature metadata has an unexpected text count")
    return audio_cache, text_cache, metadata


def _ctc_targets(row: dict[str, Any]) -> list[int]:
    try:
        return encode_cmu_phonemes(row["target_phonemes"])
    except ValueError as exc:
        raise ValueError(f"invalid CMU phoneme in target {row['sample_id']}: {exc}") from exc


def _minimum_ctc_frames(targets: list[int]) -> int:
    return len(targets) + sum(
        left == right for left, right in zip(targets[:-1], targets[1:], strict=True)
    )


def _expand_rows(
    rows: list[dict[str, Any]],
    condition: str,
    audio_cache: dict[str, Tensor],
    text_cache: dict[str, Tensor],
) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        sample_id = str(row["sample_id"])
        phonemes = _ctc_targets(row)
        audio = audio_cache[sample_id]
        if _minimum_ctc_frames(phonemes) > len(audio):
            continue
        options = row["options_by_condition"][condition]
        result.append(
            {
                "sample_id": sample_id,
                "speaker_id": row["speaker_id"],
                "audio": audio,
                "options": options,
                "candidate_tokens": [text_cache[option] for option in options],
                "candidate_phonemes": [
                    encode_cmu_phonemes(sequence)
                    for sequence in row["phonemes_by_condition"][condition]
                ],
                "target": int(row["target_index"]),
                "phonemes": phonemes,
            }
        )
    return result


def _collate(rows: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    batch = len(rows)
    max_audio = max(len(row["audio"]) for row in rows)
    max_text = max(len(tokens) for row in rows for tokens in row["candidate_tokens"])
    audio_size = int(rows[0]["audio"].shape[-1])
    text_size = int(rows[0]["candidate_tokens"][0].shape[-1])
    audio = torch.zeros(batch, max_audio, audio_size, dtype=torch.float32)
    audio_mask = torch.zeros(batch, max_audio, dtype=torch.bool)
    candidate = torch.zeros(batch, 4, max_text, text_size, dtype=torch.float32)
    candidate_mask = torch.zeros(batch, 4, max_text, dtype=torch.bool)
    audio_lengths = []
    phoneme_lengths = []
    phoneme_targets = []
    for index, row in enumerate(rows):
        length = len(row["audio"])
        audio[index, :length] = row["audio"].float()
        audio_mask[index, :length] = True
        audio_lengths.append(length)
        for option_index, tokens in enumerate(row["candidate_tokens"]):
            token_length = len(tokens)
            candidate[index, option_index, :token_length] = tokens.float()
            candidate_mask[index, option_index, :token_length] = True
        phoneme_targets.extend(row["phonemes"])
        phoneme_lengths.append(len(row["phonemes"]))
    return {
        "audio": audio.to(device),
        "audio_mask": audio_mask.to(device),
        "candidate": candidate.to(device),
        "candidate_mask": candidate_mask.to(device),
        "targets": torch.tensor([row["target"] for row in rows], dtype=torch.long, device=device),
        "audio_lengths": torch.tensor(audio_lengths, dtype=torch.long, device=device),
        "phoneme_targets": torch.tensor(phoneme_targets, dtype=torch.long, device=device),
        "phoneme_lengths": torch.tensor(phoneme_lengths, dtype=torch.long, device=device),
        "candidate_phonemes": [row["candidate_phonemes"] for row in rows],
    }


class PooledCandidateScorer(nn.Module):
    def __init__(self, audio_size: int = 384, text_size: int = 384, width: int = 128):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(audio_size + text_size + 2 * min(audio_size, text_size), width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

    def forward(self, batch: dict[str, Any]) -> Tensor:
        audio = (batch["audio"] * batch["audio_mask"].unsqueeze(-1)).sum(dim=1) / batch[
            "audio_mask"
        ].sum(dim=1, keepdim=True).clamp_min(1)
        text_mask = batch["candidate_mask"].unsqueeze(-1)
        text = (batch["candidate"] * text_mask).sum(dim=2) / text_mask.sum(dim=2).clamp_min(1)
        repeated_audio = audio[:, None].expand(-1, text.shape[1], -1)
        return self.score(
            torch.cat(
                [repeated_audio, text, (repeated_audio - text).abs(), repeated_audio * text],
                dim=-1,
            )
        ).squeeze(-1)


def _metrics(rows: list[dict[str, Any]], logits: list[list[float]]) -> dict[str, float | int]:
    values = np.asarray(logits, dtype=np.float64)
    targets = np.asarray([int(row["target"]) for row in rows], dtype=np.int64)
    probabilities = np.exp(values - values.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    correct = probabilities.argmax(axis=1) == targets
    confidence = probabilities.max(axis=1)
    ece = 0.0
    for index in range(15):
        low, high = index / 15, (index + 1) / 15
        mask = (confidence >= low) & (confidence < high if index < 14 else confidence <= high)
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean() - confidence[mask].mean()))
    one_hot = np.eye(4)[targets]
    return {
        "count": len(rows),
        "accuracy": float(correct.mean()),
        "nll": float(
            -np.log(np.maximum(probabilities[np.arange(len(rows)), targets], 1e-12)).mean()
        ),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece_15_bins": float(ece),
    }


def _weighted_metrics(
    targets: np.ndarray, logits: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(axis=1)
    correct = predictions == targets
    confidence = probabilities.max(axis=1)
    one_hot = np.eye(4)[targets]
    total = max(float(weights.sum()), 1.0)
    result = {
        "accuracy": float(np.sum(weights * correct) / total),
        "nll": float(
            np.sum(
                weights
                * -np.log(
                    np.maximum(probabilities[np.arange(len(targets)), targets], 1e-12)
                )
            )
            / total
        ),
        "brier": float(np.sum(weights * np.square(probabilities - one_hot).sum(axis=1)) / total),
    }
    ece = 0.0
    for index in range(15):
        low, high = index / 15, (index + 1) / 15
        mask = (confidence >= low) & (confidence < high if index < 14 else confidence <= high)
        bin_total = float(weights[mask].sum())
        if bin_total:
            bin_accuracy = float(np.sum(weights[mask] * correct[mask]) / bin_total)
            bin_confidence = float(np.sum(weights[mask] * confidence[mask]) / bin_total)
            ece += bin_total / total * abs(bin_accuracy - bin_confidence)
    result["ece_15_bins"] = ece
    return result


def _paired_speaker_bootstrap(
    rows: list[dict[str, Any]],
    logits_by_arm: dict[str, np.ndarray],
    *,
    seed: int = 17,
    replicates: int = 10_000,
) -> dict[str, Any]:
    speakers = sorted({str(row["speaker_id"]) for row in rows})
    if len(speakers) < 2 or replicates < 100:
        raise ValueError("paired speaker bootstrap needs >=2 speakers and >=100 replicates")
    speaker_index = {speaker: index for index, speaker in enumerate(speakers)}
    row_groups = np.asarray([speaker_index[str(row["speaker_id"])] for row in rows])
    targets = np.asarray([int(row["target"]) for row in rows], dtype=np.int64)
    comparisons = {
        "shared_crossattn_ce_minus_pooled_ce": ("shared_crossattn_ce", "pooled_ce"),
        "ctc_branch_minus_shared_crossattn": ("ctc_branch", "shared_crossattn_ctc"),
        "crossattn_ctc_ensemble_minus_shared_crossattn": (
            "crossattn_ctc_ensemble",
            "shared_crossattn_ctc",
        ),
        "pooled_cross_ensemble_minus_pooled_ce": (
            "pooled_cross_ensemble",
            "pooled_ce",
        ),
    }
    rng = random.Random(seed)
    metrics = ("accuracy", "nll", "brier", "ece_15_bins")
    samples = {
        comparison: {metric: [] for metric in metrics} for comparison in comparisons
    }
    for _ in range(replicates):
        chosen = [rng.randrange(len(speakers)) for _ in speakers]
        group_counts = np.bincount(chosen, minlength=len(speakers))
        weights = group_counts[row_groups].astype(np.float64)
        summary = {
            arm: _weighted_metrics(targets, logits, weights)
            for arm, logits in logits_by_arm.items()
        }
        for comparison, (candidate, baseline) in comparisons.items():
            for metric in metrics:
                samples[comparison][metric].append(
                    summary[candidate][metric] - summary[baseline][metric]
                )
    result = {}
    for comparison, metric_values in samples.items():
        result[comparison] = {}
        for metric, values in metric_values.items():
            ordered = sorted(values)
            result[comparison][metric] = {
                "mean_difference": float(np.mean(ordered)),
                "percentile_95_ci": [
                    ordered[math.floor(0.025 * (replicates - 1))],
                    ordered[math.floor(0.975 * (replicates - 1))],
                ],
            }
    return {
        "unit": "speaker; all sampled utterances retained within group",
        "speaker_groups": len(speakers),
        "replicates": replicates,
        "seed": seed,
        "selection_affected_validation": True,
        "metrics": result,
    }


def _ctc_option_scores(log_probs: Tensor, candidates: list[list[int]]) -> list[float]:
    """Length-normalized CTC transcript scores for the supplied candidate strings."""
    time_steps = log_probs.shape[0]
    lengths = torch.tensor([len(tokens) for tokens in candidates], device=log_probs.device)
    targets = torch.tensor(
        [token for option in candidates for token in option],
        dtype=torch.long,
        device=log_probs.device,
    )
    repeated = log_probs[:, None, :].expand(-1, len(candidates), -1).contiguous()
    input_lengths = torch.full_like(lengths, time_steps)
    losses = F.ctc_loss(
        repeated,
        targets,
        input_lengths,
        lengths,
        blank=0,
        reduction="none",
        zero_infinity=False,
    )
    scores = -losses / lengths.clamp_min(1)
    for index, option in enumerate(candidates):
        if _minimum_ctc_frames(option) > time_steps:
            scores[index] = -torch.inf
    return scores.float().cpu().tolist()


def _predict(
    model: nn.Module,
    rows: list[dict[str, Any]],
    device: torch.device,
    batch_size: int,
    *,
    include_ctc: bool = False,
) -> tuple[
    dict[str, Any], list[dict[str, Any]], list[list[float]], list[list[float]] | None
]:
    model.eval()
    all_logits = []
    all_ctc_logits = []
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            current = rows[start : start + batch_size]
            batch = _collate(current, device)
            if isinstance(model, PooledCandidateScorer):
                logits = model(batch)
            else:
                logits, phoneme_log_probs = model(
                    batch["audio"], batch["candidate"], batch["audio_mask"], batch["candidate_mask"]
                )
            for index, row in enumerate(current):
                values = logits[index].detach().float().cpu().tolist()
                all_logits.append(values)
                ctc_values = None
                if include_ctc and isinstance(model, SharedAudioTextDecision):
                    ctc_values = _ctc_option_scores(
                        phoneme_log_probs[: len(row["audio"]), index], row["candidate_phonemes"]
                    )
                    all_ctc_logits.append(ctc_values)
                probs = torch.softmax(logits[index].float(), dim=-1).cpu().tolist()
                prediction = {
                        "sample_id": row["sample_id"],
                        "speaker_id": row["speaker_id"],
                        "target_index": row["target"],
                        "prediction_index": int(np.argmax(values)),
                        "options": row["options"],
                        "probabilities": probs,
                    }
                if ctc_values is not None:
                    prediction["ctc_logits"] = ctc_values
                    prediction["ctc_probabilities"] = torch.softmax(
                        torch.tensor(ctc_values), dim=-1
                    ).tolist()
                predictions.append(prediction)
    return (
        _metrics(rows, all_logits),
        predictions,
        all_logits,
        all_ctc_logits if all_ctc_logits else None,
    )


def _gradient_cosine(
    model: SharedAudioTextDecision, batch: dict[str, Any], phoneme_weight: float
) -> dict[str, float]:
    option_logits, phoneme_log_probs = model(
        batch["audio"], batch["candidate"], batch["audio_mask"], batch["candidate_mask"]
    )
    choice = F.cross_entropy(option_logits.float(), batch["targets"])
    phoneme = F.ctc_loss(
        phoneme_log_probs.float(),
        batch["phoneme_targets"],
        batch["audio_lengths"],
        batch["phoneme_lengths"],
        blank=0,
        zero_infinity=False,
    )
    parameter = model.audio_projection.weight
    grad_choice = torch.autograd.grad(choice, parameter, retain_graph=True)[0].flatten()
    grad_phoneme = torch.autograd.grad(phoneme, parameter)[0].flatten()
    cosine = F.cosine_similarity(grad_choice, grad_phoneme, dim=0)
    choice_norm = grad_choice.norm()
    phoneme_norm = grad_phoneme.norm()
    return {
        "choice_loss": float(choice.detach()),
        "phoneme_ctc_loss": float(phoneme.detach()),
        "shared_audio_projection_gradient_cosine": float(cosine.detach()),
        "phoneme_weight": phoneme_weight,
        "choice_gradient_norm": float(choice_norm.detach()),
        "unweighted_phoneme_gradient_norm": float(phoneme_norm.detach()),
        "weighted_phoneme_to_choice_gradient_norm_ratio": float(
            (phoneme_weight * phoneme_norm / choice_norm.clamp_min(1e-12)).detach()
        ),
    }


def _choose_training_only_ctc_weight(
    model: SharedAudioTextDecision,
    examples: list[dict[str, Any]],
    device: torch.device,
    max_weight: float,
) -> dict[str, float]:
    """Cap initial auxiliary shared-latent gradient norm at 20% of choice CE."""
    batch = _collate(examples, device)
    logits, phoneme_log_probs = model(
        batch["audio"], batch["candidate"], batch["audio_mask"], batch["candidate_mask"]
    )
    choice = F.cross_entropy(logits.float(), batch["targets"])
    phoneme = F.ctc_loss(
        phoneme_log_probs.float(),
        batch["phoneme_targets"],
        batch["audio_lengths"],
        batch["phoneme_lengths"],
        blank=0,
        zero_infinity=False,
    )
    parameter = model.audio_projection.weight
    choice_gradient = torch.autograd.grad(choice, parameter, retain_graph=True)[0]
    phoneme_gradient = torch.autograd.grad(phoneme, parameter)[0]
    choice_norm = choice_gradient.float().norm()
    phoneme_norm = phoneme_gradient.float().norm()
    if not torch.isfinite(choice_norm) or not torch.isfinite(phoneme_norm):
        raise FloatingPointError("non-finite initial loss gradient while balancing CTC weight")
    if choice_norm <= 0:
        raise FloatingPointError("initial decision loss has zero gradient")
    actual_weight = (
        min(max_weight, 0.2 * float(choice_norm / phoneme_norm))
        if phoneme_norm > 0
        else max_weight
    )
    return {
        "method": "initial seed-17 training batch; CTC shared-projection gradient <= 20% of CE",
        "max_phoneme_weight": max_weight,
        "actual_phoneme_weight": actual_weight,
        "initial_choice_loss": float(choice.detach()),
        "initial_phoneme_ctc_loss": float(phoneme.detach()),
        "initial_choice_gradient_norm": float(choice_norm.detach()),
        "initial_unweighted_phoneme_gradient_norm": float(phoneme_norm.detach()),
        "initial_weighted_phoneme_to_choice_gradient_norm_ratio": float(
            actual_weight * phoneme_norm / choice_norm.clamp_min(1e-12)
        ),
    }


def _train_arm(
    name: str,
    train_rows: list[dict[str, Any]],
    validation_rows: dict[str, list[dict[str, Any]]],
    *,
    device: torch.device,
    seed: int,
    max_steps: int,
    batch_size: int,
    eval_interval: int,
    learning_rate: float,
    phoneme_weight: float,
    output: Path,
) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model: nn.Module
    if name == "pooled_ce":
        model = PooledCandidateScorer().to(device)
    else:
        model = SharedAudioTextDecision(
            audio_size=384,
            text_size=384,
            width=128,
            heads=4,
            phoneme_classes=PHONE_CLASSES,
        ).to(device)
    weight_diagnostic = (
        _choose_training_only_ctc_weight(
            model, train_rows[: min(batch_size, len(train_rows))], device, phoneme_weight
        )
        if name == "shared_crossattn_ctc"
        else {"actual_phoneme_weight": 0.0}
    )
    effective_phoneme_weight = float(weight_diagnostic["actual_phoneme_weight"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)
    selected_train = train_rows[: min(512, len(train_rows))]
    history = []
    best_nll = math.inf
    best_step = 0
    best_state = None
    update = 0
    consumed_ids: list[str] = []
    train_started = time.perf_counter()
    sample_order = list(range(len(train_rows)))
    epoch = 0
    while update < max_steps:
        rng = random.Random(seed + epoch)
        rng.shuffle(sample_order)
        epoch_losses = []
        for start in range(0, len(sample_order), batch_size):
            if update >= max_steps:
                break
            indexes = sample_order[start : start + batch_size]
            if len(indexes) < 2:
                continue
            examples = [train_rows[index] for index in indexes]
            consumed_ids.extend(str(example["sample_id"]) for example in examples)
            batch = _collate(examples, device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            if name == "pooled_ce":
                logits = model(batch)
                choice_loss = F.cross_entropy(logits.float(), batch["targets"])
                loss = choice_loss
                phoneme_loss = torch.zeros((), device=device)
            else:
                logits, phoneme_log_probs = model(
                    batch["audio"], batch["candidate"], batch["audio_mask"], batch["candidate_mask"]
                )
                choice_loss = F.cross_entropy(logits.float(), batch["targets"])
                weight = effective_phoneme_weight
                loss, choice_loss, phoneme_loss = multitask_audio_loss(
                    logits,
                    batch["targets"],
                    phoneme_log_probs,
                    batch["phoneme_targets"],
                    batch["audio_lengths"],
                    batch["phoneme_lengths"],
                    phoneme_weight=weight,
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in {name} at update {update + 1}")
            loss.backward()
            if any(
                parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            ):
                raise FloatingPointError(f"non-finite gradient in {name} at update {update + 1}")
            optimizer.step()
            scheduler.step()
            update += 1
            epoch_losses.append(float(loss.detach()))
            should_eval = update % eval_interval == 0 or update == max_steps
            if should_eval:
                evaluation_started = time.perf_counter()
                val_metrics = {}
                val_ctc_metrics = {}
                val_predictions = {}
                for condition, rows in validation_rows.items():
                    metrics, predictions, _, ctc_logits = _predict(
                        model,
                        rows,
                        device,
                        batch_size,
                        include_ctc=name == "shared_crossattn_ctc",
                    )
                    val_metrics[condition] = metrics
                    val_predictions[condition] = predictions
                    if ctc_logits is not None:
                        val_ctc_metrics[condition] = _metrics(rows, ctc_logits)
                train_metrics, _, _, _ = _predict(model, selected_train, device, batch_size)
                selection_nll = float(val_metrics["hard"]["nll"])
                record: dict[str, Any] = {
                    "step": update,
                    "epoch": epoch + 1,
                    "train_recent_ce": float(np.mean(epoch_losses)),
                    "fixed_train_subset": train_metrics,
                    "validation": val_metrics,
                    "validation_ctc_transcript_branch": val_ctc_metrics,
                    "selection_metric": "validation_hard_nll",
                    "selection_value": selection_nll,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "elapsed_seconds": time.perf_counter() - train_started,
                }
                if device.type == "cuda":
                    record["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device)
                if name == "shared_crossattn_ctc" and update in {
                    256,
                    512,
                    768,
                    1024,
                    1280,
                    1536,
                    1792,
                    2048,
                }:
                    record["gradient_diagnostic"] = _gradient_cosine(
                        model, _collate(examples, device), effective_phoneme_weight
                    )
                record["evaluation_seconds"] = time.perf_counter() - evaluation_started
                history.append(record)
                if selection_nll < best_nll:
                    best_nll = selection_nll
                    best_step = update
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    torch.save(best_state, output / f"{name}-best.pt")
                    for condition, predictions in val_predictions.items():
                        path = output / f"{name}-best-{condition}-predictions.jsonl"
                        path.write_text(
                            "".join(
                                json.dumps(item, ensure_ascii=False) + "\n"
                                for item in predictions
                            ),
                            encoding="utf-8",
                        )
                with (output / f"{name}-history.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                epoch_losses = []
        epoch += 1
    if best_state is None:
        raise RuntimeError(f"no validation checkpoint selected for {name}")
    consumed_counts = Counter(consumed_ids)
    final_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    torch.save(final_state, output / f"{name}-final.pt")
    model.load_state_dict(best_state)
    reloaded_metrics, reloaded_predictions, _, reloaded_ctc_logits = _predict(
        model,
        validation_rows["hard"],
        device,
        batch_size,
        include_ctc=name == "shared_crossattn_ctc",
    )
    saved_predictions = _read_jsonl(output / f"{name}-best-hard-predictions.jsonl")
    if reloaded_predictions != saved_predictions:
        raise RuntimeError(f"best checkpoint reload prediction mismatch for {name}")
    report = {
        "arm": name,
        "trainable_parameter_count": sum(p.numel() for p in model.parameters()),
        "phoneme_weight_diagnostic": weight_diagnostic,
        "optimizer_updates": update,
        "unique_train_examples": len(train_rows),
        "consumed_example_occurrences": len(consumed_ids),
        "unique_examples_consumed": len(consumed_counts),
        "repeated_example_occurrences": len(consumed_ids) - len(consumed_counts),
        "maximum_repeats_per_example": max(consumed_counts.values()),
        "sample_order_sha256": hashlib.sha256("\n".join(consumed_ids).encode()).hexdigest(),
        "selected_step": best_step,
        "selected_validation_hard_nll": best_nll,
        "selected_validation_hard_metrics": reloaded_metrics,
        "selected_validation_hard_ctc_transcript_metrics": (
            _metrics(validation_rows["hard"], reloaded_ctc_logits)
            if reloaded_ctc_logits is not None
            else None
        ),
        "final_checkpoint_sha256": _sha256_file(output / f"{name}-final.pt"),
        "best_checkpoint_sha256": _sha256_file(output / f"{name}-best.pt"),
        "training_seconds": time.perf_counter() - train_started,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }
    _write_json(output / f"{name}-report.json", report)
    return {"state": best_state, "report": report}


def main() -> None:
    args = _args()
    run_started = datetime.now(UTC)
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to reuse training output directory: {output}")
    if args.audio_revision != AUDIO_REVISION or args.text_revision != TEXT_REVISION:
        raise ValueError("unexpected frozen model revision")
    if min(args.max_steps, args.batch_size, args.eval_interval) < 1:
        raise ValueError("steps, batch size, and validation interval must be positive")
    if args.max_steps % args.eval_interval:
        raise ValueError("max steps must be a multiple of the validation interval")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is requested but unavailable")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    dataset_dir = args.dataset_dir.resolve()
    corpus_root = args.corpus_root.resolve()
    dataset_manifest_path = dataset_dir / "dataset-manifest.json"
    manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    validate_librispeech_training_source(manifest)
    train_original = _read_jsonl(dataset_dir / "train.jsonl")
    validation_original = _read_jsonl(dataset_dir / "validation.jsonl")
    if _sha256_file(dataset_dir / "train.jsonl") != manifest.get("train_jsonl_sha256"):
        raise ValueError("frozen train manifest hash mismatch")
    if _sha256_file(dataset_dir / "validation.jsonl") != manifest.get("validation_jsonl_sha256"):
        raise ValueError("frozen validation manifest hash mismatch")
    if not train_original or not validation_original:
        raise ValueError("train and validation examples must both be nonempty")
    train_speakers = {str(row["speaker_id"]) for row in train_original}
    validation_speakers = {str(row["speaker_id"]) for row in validation_original}
    train_ids = {str(row["sample_id"]) for row in train_original}
    validation_ids = {str(row["sample_id"]) for row in validation_original}
    train_texts = {" ".join(str(row["target_text"]).upper().split()) for row in train_original}
    validation_texts = {
        " ".join(str(row["target_text"]).upper().split()) for row in validation_original
    }
    train_media = {str(row["media_sha256"]) for row in train_original}
    validation_media = {str(row["media_sha256"]) for row in validation_original}
    if train_speakers & validation_speakers or train_ids & validation_ids:
        raise ValueError("speaker/sample overlap between train and validation")
    if train_texts & validation_texts or train_media & validation_media:
        raise ValueError("normalized target/media overlap between train and validation")
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, local_files_only=True)
    train_rows, train_too_long = _token_lengths(tokenizer, train_original)
    validation_rows, validation_too_long = _token_lengths(tokenizer, validation_original)
    del tokenizer
    train_ids = {str(row["sample_id"]) for row in train_rows}
    validation_ids = {str(row["sample_id"]) for row in validation_rows}
    if train_ids & validation_ids or not train_rows or not validation_rows:
        raise ValueError("token-length filtering produced overlap or an empty split")
    output.mkdir(parents=True, exist_ok=False)
    audio_weights_path = args.audio_model / "model.safetensors"
    text_weights_path = args.text_model / "model.safetensors"
    effective_config = {
        "seed": args.seed,
        "max_steps_each_arm": args.max_steps,
        "batch_size": args.batch_size,
        "validation_interval": args.eval_interval,
        "learning_rate": args.learning_rate,
        "scheduler": "cosine annealing over each full arm budget",
        "phoneme_weight_max": args.phoneme_weight,
        "phoneme_weight_policy": (
            "training-only initial shared-gradient ratio cap: auxiliary <= 0.20 * choice"
        ),
        "audio_revision": args.audio_revision,
        "text_revision": args.text_revision,
        "frozen_weight_bytes": audio_weights_path.stat().st_size + text_weights_path.stat().st_size,
        "repository_config_sha256": _sha256_file(
            Path("configs/pretrained_reuse/librispeech_multitask_audio_v0.yaml").resolve()
        ),
        "train_rows_before_length_filter": len(train_original),
        "validation_rows_before_length_filter": len(validation_original),
        "train_rows_over_64_option_tokens": train_too_long,
        "validation_rows_over_64_option_tokens": validation_too_long,
        "frozen_feature_source": str(args.frozen_feature_source.resolve())
        if args.frozen_feature_source
        else None,
        "sealed_audit_loaded": False,
        "model_arms": ["pooled_ce", "shared_crossattn_ce", "shared_crossattn_ctc"],
        "ensemble": "equal-weight mean of best pooled_ce and best shared_crossattn_ce logits",
    }
    _write_json(output / "effective-config.json", effective_config)
    if args.preflight_only:
        print(json.dumps(effective_config, indent=2))
        return
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    feature_rows_by_id = {str(row["sample_id"]): row for row in train_rows + validation_rows}
    feature_rows = list(feature_rows_by_id.values())
    candidate_texts = sorted(
        {
            option
            for row in train_rows + validation_rows
            for options in row["options_by_condition"].values()
            for option in options
        }
    )
    source_manifest_sha256 = _sha256_file(dataset_manifest_path)
    train_sha256 = _sha256_file(dataset_dir / "train.jsonl")
    validation_sha256 = _sha256_file(dataset_dir / "validation.jsonl")
    if args.frozen_feature_source:
        audio_cache, text_cache, cached_metadata = _load_frozen_feature_source(
            args.frozen_feature_source.resolve(),
            dataset_manifest_sha256=source_manifest_sha256,
            train_sha256=train_sha256,
            validation_sha256=validation_sha256,
            audio_model=args.audio_model,
            text_model=args.text_model,
            audio_ids=set(feature_rows_by_id),
            candidate_texts=set(candidate_texts),
        )
        audio_seconds = float(cached_metadata["audio_seconds"])
        text_seconds = float(cached_metadata["text_seconds"])
        frozen_parameter_counts = cached_metadata["frozen_parameter_counts"]
        cache_path = args.frozen_feature_source.resolve() / "frozen-features.pt"
        cache_reused = True
    else:
        audio_cache, sample_lengths, audio_seconds, audio_parameter_count = (
            _extract_audio_features(feature_rows, corpus_root, args.audio_model, device)
        )
        text_cache, text_seconds, text_parameter_count = _extract_text_features(
            candidate_texts, args.text_model, device
        )
        frozen_parameter_counts = {
            "whisper_tiny": audio_parameter_count,
            "minilm_l3": text_parameter_count,
        }
        cache_path = output / "frozen-features.pt"
        torch.save({"audio": audio_cache, "text": text_cache}, cache_path)
        cache_reused = False
    cache_sha256 = _sha256_file(cache_path)
    cache_bytes = cache_path.stat().st_size
    _write_json(
        output / "feature-extraction.json",
        {
            "unique_audio_assets": len(audio_cache),
            "unique_option_texts": len(text_cache),
            "audio_seconds": audio_seconds,
            "text_seconds": text_seconds,
            "cache_bytes": cache_bytes,
            "cache_sha256": cache_sha256,
            "cache_path": str(cache_path),
            "cache_reused": cache_reused,
            "whisper_weights_sha256": _sha256_file(args.audio_model / "model.safetensors"),
            "minilm_weights_sha256": _sha256_file(args.text_model / "model.safetensors"),
            "frozen_parameter_counts": frozen_parameter_counts,
            "media_sample_lengths": len(audio_cache),
        },
    )
    _write_json(
        output / "feature-cache-provenance.json",
        {
            "dataset_manifest_sha256": source_manifest_sha256,
            "train_jsonl_sha256": train_sha256,
            "validation_jsonl_sha256": validation_sha256,
            "audio_revision": args.audio_revision,
            "text_revision": args.text_revision,
            "audio_weights_sha256": _sha256_file(args.audio_model / "model.safetensors"),
            "text_weights_sha256": _sha256_file(args.text_model / "model.safetensors"),
            "audio_id_set_sha256": _ordered_strings_sha256(set(feature_rows_by_id)),
            "candidate_text_set_sha256": _ordered_strings_sha256(set(candidate_texts)),
            "cache_sha256": cache_sha256,
            "cache_bytes": cache_bytes,
        },
    )
    train_examples = _expand_rows(train_rows, "hard", audio_cache, text_cache)
    validation_examples = {
        condition: _expand_rows(validation_rows, condition, audio_cache, text_cache)
        for condition in ("hard", "random")
    }
    common_validation_ids = set(row["sample_id"] for row in validation_examples["hard"]) & set(
        row["sample_id"] for row in validation_examples["random"]
    )
    validation_examples = {
        condition: [row for row in rows if row["sample_id"] in common_validation_ids]
        for condition, rows in validation_examples.items()
    }
    train_speakers = {row["speaker_id"] for row in train_examples}
    val_speakers = {row["speaker_id"] for row in validation_examples["hard"]}
    if train_speakers & val_speakers:
        raise ValueError("feature-ready train/validation speaker overlap")
    _write_json(
        output / "feature-ready-counts.json",
        {
            "train_unique_examples": len(train_examples),
            "train_unique_speakers": len(train_speakers),
            "validation_paired_examples": len(validation_examples["hard"]),
            "validation_speakers": len(val_speakers),
            "ctc_ineligible_train_rows_removed": len(train_rows) - len(train_examples),
            "ctc_ineligible_validation_rows_removed": len(validation_rows)
            - len(validation_examples["hard"]),
            "validation_hard_random_target_ids_identical": True,
        },
    )
    if args.evaluate_only:
        if args.evaluate_reference_checkpoints is None:
            raise ValueError("--evaluate-only requires --evaluate-reference-checkpoints")
        reference_dir = args.evaluate_reference_checkpoints.resolve()
        reference_models: dict[str, nn.Module] = {
            "pooled_ce": PooledCandidateScorer().to(device),
            "shared_crossattn_ce": SharedAudioTextDecision(
                384, 384, width=128, heads=4, phoneme_classes=PHONE_CLASSES
            ).to(device),
            "shared_crossattn_ctc": SharedAudioTextDecision(
                384, 384, width=128, heads=4, phoneme_classes=PHONE_CLASSES
            ).to(device),
        }
        reference_metrics: dict[str, Any] = {
            "scope": (
                "fixed reference checkpoints evaluated once on current train-clean-360 validation"
            ),
            "selection_or_training_performed": False,
            "sealed_audit_loaded": False,
            "checkpoint_dir": str(reference_dir),
            "conditions": {},
        }
        reference_logits: dict[str, dict[str, np.ndarray]] = {
            condition: {} for condition in validation_examples
        }
        for name, model in reference_models.items():
            checkpoint = reference_dir / f"{name}-best.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            reference_metrics[name] = {"checkpoint_sha256": _sha256_file(checkpoint)}
            for condition, rows in validation_examples.items():
                include_ctc = name == "shared_crossattn_ctc"
                metrics, predictions, logits, ctc_logits = _predict(
                    model, rows, device, args.batch_size, include_ctc=include_ctc
                )
                reference_logits[condition][name] = np.asarray(logits)
                if include_ctc:
                    if ctc_logits is None:
                        raise RuntimeError("reference CTC checkpoint emitted no candidate scores")
                    ctc_array = np.asarray(ctc_logits)
                    decision_log_probs = np.asarray(logits) - np.logaddexp.reduce(
                        np.asarray(logits), axis=1, keepdims=True
                    )
                    ctc_log_probs = ctc_array - np.logaddexp.reduce(
                        ctc_array, axis=1, keepdims=True
                    )
                    reference_metrics["conditions"].setdefault(condition, {})[name] = {
                        "cross_attention": metrics,
                        "ctc_transcript_branch": _metrics(rows, ctc_array.tolist()),
                        "equal_weight_log_probability_pool": _metrics(
                            rows, (0.5 * (decision_log_probs + ctc_log_probs)).tolist()
                        ),
                    }
                else:
                    reference_metrics["conditions"].setdefault(condition, {})[name] = metrics
                path = output / f"reference-{name}-{condition}-predictions.jsonl"
                path.write_text(
                    "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in predictions),
                    encoding="utf-8",
                )
        for condition, rows in validation_examples.items():
            pooled_cross = 0.5 * (
                reference_logits[condition]["pooled_ce"]
                + reference_logits[condition]["shared_crossattn_ce"]
            )
            reference_metrics["conditions"][condition]["pooled_plus_cross_attention"] = _metrics(
                rows, pooled_cross.tolist()
            )
        reference_metrics["dataset_manifest_sha256"] = source_manifest_sha256
        reference_metrics["train_jsonl_sha256"] = train_sha256
        reference_metrics["validation_jsonl_sha256"] = validation_sha256
        reference_metrics["validation_ids_sha256"] = hashlib.sha256(
            "\n".join(row["sample_id"] for row in validation_examples["hard"]).encode()
        ).hexdigest()
        _write_json(output / "reference-evaluation-report.json", reference_metrics)
        return
    arms = {}
    model_count = {}
    for arm in ("pooled_ce", "shared_crossattn_ce", "shared_crossattn_ctc"):
        arms[arm] = _train_arm(
            arm,
            train_examples,
            validation_examples,
            device=device,
            seed=args.seed,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            eval_interval=args.eval_interval,
            learning_rate=args.learning_rate,
            phoneme_weight=args.phoneme_weight,
            output=output,
        )
        model_count[arm] = arms[arm]["report"]["trainable_parameter_count"]
    pooled = PooledCandidateScorer().to(device)
    pooled.load_state_dict(arms["pooled_ce"]["state"])
    cross = SharedAudioTextDecision(384, 384, width=128, heads=4, phoneme_classes=PHONE_CLASSES).to(
        device
    )
    cross.load_state_dict(arms["shared_crossattn_ce"]["state"])
    multitask_model = SharedAudioTextDecision(
        384, 384, width=128, heads=4, phoneme_classes=PHONE_CLASSES
    ).to(device)
    multitask_model.load_state_dict(arms["shared_crossattn_ctc"]["state"])
    ensemble_metrics = {"pooled_plus_cross_attention": {}, "cross_attention_plus_ctc": {}}
    ensemble_predictions = {}
    hard_validation_logits: dict[str, np.ndarray] = {}
    for condition, rows in validation_examples.items():
        _, pooled_predictions, pooled_logits, _ = _predict(
            pooled, rows, device, args.batch_size
        )
        _, cross_predictions, cross_logits, _ = _predict(cross, rows, device, args.batch_size)
        logits = (np.asarray(pooled_logits) + np.asarray(cross_logits)) / 2
        ensemble_metrics["pooled_plus_cross_attention"][condition] = _metrics(
            rows, logits.tolist()
        )
        _, multitask_predictions, decision_logits, ctc_logits = _predict(
            multitask_model, rows, device, args.batch_size, include_ctc=True
        )
        if ctc_logits is None:
            raise RuntimeError("multi-task model did not emit CTC candidate scores")
        ctc_array = np.asarray(ctc_logits)
        decision_array = np.asarray(decision_logits)
        decision_log_probs = decision_array - np.logaddexp.reduce(
            decision_array, axis=1, keepdims=True
        )
        ctc_log_probs = ctc_array - np.logaddexp.reduce(ctc_array, axis=1, keepdims=True)
        joint_log_probs = 0.5 * (decision_log_probs + ctc_log_probs)
        if condition == "hard":
            hard_validation_logits = {
                "pooled_ce": np.asarray(pooled_logits),
                "shared_crossattn_ce": np.asarray(cross_logits),
                "shared_crossattn_ctc": decision_array,
                "ctc_branch": ctc_array,
                "crossattn_ctc_ensemble": joint_log_probs,
                "pooled_cross_ensemble": np.asarray(logits),
            }
        ensemble_metrics["cross_attention_plus_ctc"][condition] = {
            "cross_attention": _metrics(rows, decision_array.tolist()),
            "ctc_transcript_branch": _metrics(rows, ctc_array.tolist()),
            "equal_weight_log_probability_pool": _metrics(rows, joint_log_probs.tolist()),
        }
        ensemble_predictions[condition] = [
            {
                "sample_id": row["sample_id"],
                "target_index": row["target"],
                "pooled_cross_prediction_index": int(np.argmax(logits[index])),
                "pooled_cross_probabilities": torch.softmax(
                    torch.tensor(logits[index]), dim=-1
                ).tolist(),
                "pooled_prediction_index": pooled_predictions[index]["prediction_index"],
                "crossattn_prediction_index": cross_predictions[index]["prediction_index"],
                "ctc_prediction_index": multitask_predictions[index]["prediction_index"],
                "ctc_probabilities": multitask_predictions[index]["ctc_probabilities"],
                "joint_prediction_index": int(np.argmax(joint_log_probs[index])),
                "joint_probabilities": np.exp(joint_log_probs[index]).tolist(),
            }
            for index, row in enumerate(rows)
        ]
        path = output / f"ensemble-best-{condition}-predictions.jsonl"
        path.write_text(
            "".join(json.dumps(item) + "\n" for item in ensemble_predictions[condition]),
            encoding="utf-8",
        )
    ensemble_metrics["paired_speaker_bootstrap_hard_validation"] = _paired_speaker_bootstrap(
        validation_examples["hard"], hard_validation_logits, seed=args.seed, replicates=10_000
    )
    _write_json(output / "ensemble-report.json", ensemble_metrics)
    _write_json(
        output / "run-report.json",
        {
            "status": "completed",
            "started_at_utc": run_started.isoformat(),
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "source_dataset_manifest_sha256": _sha256_file(dataset_manifest_path),
            "train_manifest_sha256": _sha256_file(dataset_dir / "train.jsonl"),
            "validation_manifest_sha256": _sha256_file(dataset_dir / "validation.jsonl"),
            "effective_config_sha256": _sha256_file(output / "effective-config.json"),
            "source_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
            ).stdout.strip(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory
            if device.type == "cuda"
            else None,
            "torch_version": torch.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "python_version": __import__("platform").python_version(),
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            "arms": {name: value["report"] for name, value in arms.items()},
            "trainable_parameter_counts": model_count,
            "frozen_parameter_counts": frozen_parameter_counts,
            "total_runtime_parameter_counts": {
                name: sum(frozen_parameter_counts.values())
                + value["report"]["trainable_parameter_count"]
                for name, value in arms.items()
            },
            "frozen_weight_bytes": audio_weights_path.stat().st_size
            + text_weights_path.stat().st_size,
            "ensemble_validation": ensemble_metrics,
            "training_performed": True,
            "sealed_audit_loaded": False,
        },
    )


if __name__ == "__main__":
    main()
