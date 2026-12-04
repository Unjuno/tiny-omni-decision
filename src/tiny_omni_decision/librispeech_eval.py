"""Lightweight helpers for paired LibriSpeech evaluation diagnostics."""

from __future__ import annotations

import hashlib
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np


def metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot score an empty prediction set")
    probabilities = np.asarray([row["probabilities"] for row in rows], dtype=np.float64)
    targets = np.asarray([row["target_index"] for row in rows], dtype=np.int64)
    if probabilities.shape != (len(rows), 4) or not np.isfinite(probabilities).all():
        raise ValueError("expected finite four-option probabilities")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("runtime probabilities are not normalized")
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    one_hot = np.eye(4, dtype=np.float64)[targets]
    ece = 0.0
    bin_counts = []
    for index in range(15):
        low, high = index / 15, (index + 1) / 15
        mask = (confidence >= low) & (
            confidence < high if index < 14 else confidence <= high
        )
        bin_counts.append(int(mask.sum()))
        if mask.any():
            ece += mask.mean() * abs(float(correct[mask].mean() - confidence[mask].mean()))
    target_prob = probabilities[np.arange(len(rows)), targets]
    return {
        "count": len(rows),
        "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.maximum(target_prob, 1e-12)).mean()),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece_15_bins": float(ece),
        "ece_bin_counts": bin_counts,
        "mean_confidence": float(confidence.mean()),
    }


def paired_speaker_bootstrap(
    examples: list[dict[str, Any]],
    predictions: dict[str, list[dict[str, Any]]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    if replicates < 100:
        raise ValueError("speaker bootstrap needs at least 100 replicates")
    speakers = sorted({row["speaker_id"] for row in examples})
    by_speaker: dict[str, dict[str, list[dict[str, Any]]]] = {
        speaker: {condition: [] for condition in predictions} for speaker in speakers
    }
    for condition, rows in predictions.items():
        by_id = {row["sample_id"]: row for row in rows}
        for example in examples:
            try:
                prediction = by_id[example["id"]]
            except KeyError as error:
                raise ValueError(f"missing prediction for {example['id']}") from error
            by_speaker[example["speaker_id"]][condition].append(prediction)
    rng = np.random.default_rng(seed)
    metric_names = ("accuracy", "nll", "brier", "ece_15_bins")
    values: dict[str, list[float]] = {key: [] for key in metric_names}
    for _ in range(replicates):
        sampled = rng.choice(speakers, size=len(speakers), replace=True)
        sampled_rows = {
            condition: [row for speaker in sampled for row in by_speaker[speaker][condition]]
            for condition in predictions
        }
        random_metrics = metric_summary(sampled_rows["random_distractors"])
        hard_metrics = metric_summary(sampled_rows["hard_distractors"])
        for metric in values:
            values[metric].append(hard_metrics[metric] - random_metrics[metric])
    intervals = {}
    for metric, samples in values.items():
        samples.sort()
        intervals[metric] = {
            "mean_difference": float(np.mean(samples)),
            "percentile_95_ci": [
                samples[math.floor(0.025 * (replicates - 1))],
                samples[math.floor(0.975 * (replicates - 1))],
            ],
        }
    return {
        "unit": "speaker ID; all rows of sampled speaker retained",
        "speaker_groups": len(speakers),
        "replicates": replicates,
        "seed": seed,
        "low_power": len(speakers) < 200,
        "difference_direction": "hard_distractors minus random_distractors",
        "metrics": intervals,
    }


def write_pcm16_wav(source: Path, destination: Path, expected_sha256: str) -> str:
    if _sha256(source) != expected_sha256:
        raise ValueError(f"source audio SHA-256 mismatch: {source}")
    if source.suffix.casefold() == ".wav":
        with wave.open(str(source), "rb") as stream:
            if (
                stream.getnchannels() != 1
                or stream.getsampwidth() != 2
                or stream.getframerate() != 16_000
            ):
                raise ValueError(f"expected mono 16 kHz PCM16 WAV: {source}")
            raw = stream.readframes(stream.getnframes())
    else:
        try:
            import av
        except ImportError as error:
            raise RuntimeError("PyAV is required to decode LibriSpeech FLAC media") from error
        samples = []
        with av.open(str(source)) as container:
            if not container.streams.audio:
                raise ValueError(f"source has no audio stream: {source}")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16_000)
            for frame in container.decode(audio=0):
                samples.extend(resampler.resample(frame))
            samples.extend(resampler.resample(None))
        if not samples:
            raise ValueError(f"source has no decoded audio samples: {source}")
        pcm = np.concatenate([frame.to_ndarray().reshape(-1) for frame in samples])
        raw = np.ascontiguousarray(pcm, dtype="<i2").tobytes()
    with wave.open(str(destination), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(raw)
    return hashlib.sha256(raw).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
