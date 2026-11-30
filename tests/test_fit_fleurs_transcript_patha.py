from __future__ import annotations

import struct

import numpy as np
import pytest
import torch

from scripts.pretrained_reuse.fit_fleurs_transcript_patha import (
    _aggregate_groups,
    _shuffle_audio_between_groups,
    chunk_waveform,
    decode_float32_wave,
    metric_summary,
)


def test_chunk_waveform_covers_every_sample_once_and_keeps_short_tail():
    waveform = np.arange(8, dtype=np.float32)
    chunks = chunk_waveform(waveform, chunk_samples=3)

    assert [len(chunk) for chunk in chunks] == [3, 3, 2]
    assert np.array_equal(np.concatenate(chunks), waveform)


def test_chunk_waveform_rejects_empty_and_nonfinite_inputs():
    with pytest.raises(ValueError, match="nonempty"):
        chunk_waveform(np.array([], dtype=np.float32), chunk_samples=3)
    with pytest.raises(ValueError, match="non-finite"):
        chunk_waveform(np.array([0.0, np.nan], dtype=np.float32), chunk_samples=3)


def test_decode_float32_wave_accepts_only_pinned_mono_float_format():
    samples = np.asarray([0.25, -0.5], dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, 16_000, 64_000, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(samples)) + samples
    payload = b"RIFF" + struct.pack("<I", len(body)) + body

    waveform, header = decode_float32_wave(payload)

    assert waveform.tolist() == pytest.approx([0.25, -0.5])
    assert header["sample_frames"] == 2


def test_decode_float32_wave_rejects_nonfinite_samples():
    samples = np.asarray([np.nan], dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, 16_000, 64_000, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(samples)) + samples
    payload = b"RIFF" + struct.pack("<I", len(body)) + body

    with pytest.raises(ValueError, match="non-finite"):
        decode_float32_wave(payload)


def test_audio_shuffle_uses_only_other_sentence_groups():
    examples = [
        {"sentence_id": 1, "audio_file": "a.wav"},
        {"sentence_id": 1, "audio_file": "b.wav"},
        {"sentence_id": 2, "audio_file": "c.wav"},
        {"sentence_id": 3, "audio_file": "d.wav"},
    ]
    features = {
        f"{name}.wav": np.asarray([index], dtype=np.float32) for index, name in enumerate("abcd")
    }

    shuffled, report = _shuffle_audio_between_groups(examples, features)

    assert set(shuffled) == set(features)
    assert report["different_source_group_for_every_recording"] is True
    assert not np.array_equal(shuffled["a.wav"], features["a.wav"])
    assert not np.array_equal(shuffled["b.wav"], features["b.wav"])


def test_metric_summary_reports_calibrated_uniform_chance():
    probabilities = np.full((4, 4), 0.25, dtype=np.float64)
    targets = np.array([0, 1, 2, 3], dtype=np.int64)

    result = metric_summary(probabilities, targets)

    assert result["n"] == 4
    assert result["accuracy"] == 0.25
    assert result["nll"] == pytest.approx(np.log(4))
    assert result["brier"] == pytest.approx(0.75)
    assert result["ece_15"] == 0.0


def test_group_aggregation_counts_sentence_once_after_multiple_recordings():
    rows = {
        "random": {
            "group_ids": torch.tensor([10, 10, 11]),
            "targets": torch.tensor([0, 0, 1]),
        },
        "phoneme_lexical_length_hard": {
            "group_ids": torch.tensor([10, 10, 11]),
            "targets": torch.tensor([0, 0, 1]),
        },
    }
    logits = {
        "random": np.array(
            [[3.0, 0.0, -1.0, -2.0], [0.0, 3.0, -1.0, -2.0], [0.0, 3.0, -1.0, -2.0]],
            dtype=np.float32,
        ),
        "phoneme_lexical_length_hard": np.array(
            [[3.0, 0.0, -1.0, -2.0], [3.0, 0.0, -1.0, -2.0], [0.0, 3.0, -1.0, -2.0]],
            dtype=np.float32,
        ),
    }

    grouped = _aggregate_groups(rows, logits)

    assert grouped["random"]["group_ids"] == [10, 11]
    assert grouped["random"]["metrics"]["n"] == 2
    assert grouped["phoneme_lexical_length_hard"]["metrics"]["n"] == 2
    assert grouped["phoneme_lexical_length_hard"]["metrics"]["accuracy"] == 1.0
