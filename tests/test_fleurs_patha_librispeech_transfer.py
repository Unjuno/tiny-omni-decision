from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("av")

from scripts.pretrained_reuse.analyze_librispeech_transfer_predictions import (
    paired_speaker_bootstrap as paired_model_bootstrap,
)
from scripts.pretrained_reuse.evaluate_fleurs_patha_librispeech_transfer import (
    paired_speaker_bootstrap,
    speaker_cluster_bootstrap,
)


def test_speaker_bootstrap_is_deterministic_and_uses_all_speakers() -> None:
    targets = np.tile(np.asarray([0, 1]), 40)
    speakers = np.repeat(np.asarray([f"speaker-{index}" for index in range(40)]), 2)
    probabilities = np.full((80, 4), 0.1)
    probabilities[np.arange(80), targets] = 0.7

    first = speaker_cluster_bootstrap(probabilities, targets, speakers, replicates=100)
    second = speaker_cluster_bootstrap(probabilities, targets, speakers, replicates=100)

    assert first == second
    assert first["clusters"] == 40
    assert first["replicates"] == 100


def test_paired_speaker_bootstrap_preserves_target_pairing() -> None:
    targets = np.tile(np.asarray([0, 1]), 40)
    speakers = np.repeat(np.asarray([f"speaker-{index}" for index in range(40)]), 2)
    random_probabilities = np.full((80, 4), 0.2)
    random_probabilities[np.arange(80), targets] = 0.4
    hard_probabilities = np.full((80, 4), 0.1)
    hard_probabilities[np.arange(80), targets] = 0.7

    result = paired_speaker_bootstrap(
        random_probabilities, hard_probabilities, targets, speakers, replicates=100
    )

    assert result["clusters"] == 40
    assert result["hard_minus_random_percentile_95_ci"]["nll"][1] < 0


def test_saved_model_comparison_bootstrap_checks_and_pairs_all_fixed_ids() -> None:
    left = {}
    right = {}
    for index in range(1938):
        target = index % 4
        speaker = f"speaker-{index % 40}"
        stronger = np.full(4, 0.1)
        stronger[target] = 0.7
        weaker = np.full(4, 0.2)
        weaker[target] = 0.4
        sample_id = f"sample-{index}"
        left[sample_id] = {
            "speaker_id": speaker,
            "target_index": target,
            "probabilities": stronger,
        }
        right[sample_id] = {
            "speaker_id": speaker,
            "target_index": target,
            "probabilities": weaker,
        }

    result = paired_model_bootstrap(left, right, replicates=100)

    assert result["clusters"] == 40
    assert result["left_minus_right"]["nll"] < 0
    assert result["percentile_95_ci"]["accuracy"] == [0.0, 0.0]
