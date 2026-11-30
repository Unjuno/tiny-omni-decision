"""Dependency-light helpers shared by the FLEURS Path A fitter and CPU tests."""

from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_fleurs_audio_archive_headers import read_wave_header

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 30 * SAMPLE_RATE


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def chunk_waveform(waveform: np.ndarray, chunk_samples: int = CHUNK_SAMPLES) -> list[np.ndarray]:
    """Partition full audio into non-overlapping chunks; never truncate the tail."""
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("waveform must be a nonempty one-dimensional array")
    if chunk_samples < 1 or not np.isfinite(waveform).all():
        raise ValueError("invalid chunk size or non-finite waveform")
    return [
        waveform[start : start + chunk_samples]
        for start in range(0, len(waveform), chunk_samples)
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


def shuffle_audio_between_groups(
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
