from __future__ import annotations

import numpy as np

from scripts.pretrained_reuse.audit_librispeech_audio_alignment import (
    _cluster_bootstrap_interval,
    _donor_component_labels,
)


def test_cluster_bootstrap_is_reproducible_and_keeps_cluster_unit() -> None:
    aligned = np.asarray([True, True, False, True, True, True])
    shuffled = np.asarray([False, False, False, False, False, False])
    clusters = ["a", "a", "a", "b", "b", "b"]

    first = _cluster_bootstrap_interval(aligned, shuffled, clusters, replicates=100)
    second = _cluster_bootstrap_interval(aligned, shuffled, clusters, replicates=100)

    assert first == second
    assert first["unit"] == "validation donor-connected component"
    assert first["clusters"] == 2
    assert first["replicates"] == 100
    assert first["accuracy_delta_correct_audio_minus_permuted"] == 5 / 6


def test_donor_component_labels_join_reused_sources_only() -> None:
    rows = [
        {
            "sample_id": "a",
            "distractor_ids_by_condition": {"exact_wordcount_hard": ["b", "x", "y"]},
        },
        {
            "sample_id": "b",
            "distractor_ids_by_condition": {"exact_wordcount_hard": ["c", "q", "r"]},
        },
        {
            "sample_id": "z",
            "distractor_ids_by_condition": {"exact_wordcount_hard": ["u", "v", "w"]},
        },
    ]

    labels = _donor_component_labels(rows)

    assert labels[0] == labels[1]
    assert labels[2] != labels[0]
