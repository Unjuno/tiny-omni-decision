from __future__ import annotations

import numpy as np

from scripts.pretrained_reuse.audit_librispeech_audio_alignment import (
    _speaker_cluster_interval,
)


def test_speaker_cluster_bootstrap_is_reproducible_and_keeps_cluster_unit() -> None:
    aligned = np.asarray([True, True, False, True, True, True])
    shuffled = np.asarray([False, False, False, False, False, False])
    speakers = ["a", "a", "a", "b", "b", "b"]

    first = _speaker_cluster_interval(aligned, shuffled, speakers, replicates=100)
    second = _speaker_cluster_interval(aligned, shuffled, speakers, replicates=100)

    assert first == second
    assert first["unit"] == "validation speaker_id cluster"
    assert first["speakers"] == 2
    assert first["replicates"] == 100
    assert first["accuracy_delta_correct_audio_minus_permuted"] == 5 / 6
