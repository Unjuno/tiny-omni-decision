from __future__ import annotations

import hashlib
import wave
from pathlib import Path

import numpy as np

from tiny_omni_decision.librispeech_eval import (
    metric_summary as _metric_summary,
)
from tiny_omni_decision.librispeech_eval import (
    paired_speaker_bootstrap as _paired_speaker_bootstrap,
)
from tiny_omni_decision.librispeech_eval import (
    write_pcm16_wav as _write_pcm16_wav,
)


def test_metric_summary_reports_four_option_calibration() -> None:
    rows = [
        {"probabilities": [0.8, 0.1, 0.05, 0.05], "target_index": 0},
        {"probabilities": [0.1, 0.7, 0.1, 0.1], "target_index": 1},
    ]
    metrics = _metric_summary(rows)
    assert metrics["count"] == 2
    assert metrics["accuracy"] == 1.0
    assert metrics["nll"] > 0
    assert metrics["brier"] > 0
    assert metrics["ece_15_bins"] > 0
    assert sum(metrics["ece_bin_counts"]) == 2


def test_paired_speaker_bootstrap_keeps_speaker_clusters() -> None:
    examples = [
        {"id": "a1", "speaker_id": "a"},
        {"id": "a2", "speaker_id": "a"},
        {"id": "b1", "speaker_id": "b"},
    ]
    random_rows = [
        {"sample_id": "a1", "target_index": 0, "probabilities": [0.7, 0.1, 0.1, 0.1]},
        {"sample_id": "a2", "target_index": 0, "probabilities": [0.7, 0.1, 0.1, 0.1]},
        {"sample_id": "b1", "target_index": 0, "probabilities": [0.7, 0.1, 0.1, 0.1]},
    ]
    hard_rows = [
        {"sample_id": "a1", "target_index": 1, "probabilities": [0.7, 0.1, 0.1, 0.1]},
        {"sample_id": "a2", "target_index": 1, "probabilities": [0.7, 0.1, 0.1, 0.1]},
        {"sample_id": "b1", "target_index": 1, "probabilities": [0.7, 0.1, 0.1, 0.1]},
    ]
    result = _paired_speaker_bootstrap(
        examples,
        {"random_distractors": random_rows, "hard_distractors": hard_rows},
        replicates=100,
        seed=17,
    )
    assert result["speaker_groups"] == 2
    assert result["low_power"] is True
    assert result["metrics"]["accuracy"]["mean_difference"] == -1.0


def test_audio_conversion_checks_source_hash_and_writes_pcm16(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    output = tmp_path / "converted.wav"
    samples = np.arange(160, dtype="<i2")
    with wave.open(str(source), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(samples.tobytes())
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    pcm_hash = _write_pcm16_wav(source, output, source_hash)
    assert output.is_file()
    assert pcm_hash == hashlib.sha256(samples.tobytes()).hexdigest()
