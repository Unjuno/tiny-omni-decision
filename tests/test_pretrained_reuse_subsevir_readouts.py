import numpy as np

from scripts.pretrained_reuse.evaluate_subsevir_dinov2_readouts import (
    _cluster_bootstrap,
    _metrics,
)


def test_subsevir_readout_metrics_match_binary_fixture():
    labels = np.asarray([0, 1, 1, 0], dtype=np.int8)
    probabilities = np.asarray([0.1, 0.8, 0.7, 0.3])

    metrics = _metrics(labels, probabilities)

    assert metrics["accuracy"] == 1.0
    assert metrics["brier"] == np.mean((probabilities - labels) ** 2)
    assert 0.0 <= metrics["ece_15_equal_width"] <= 1.0
    assert metrics["nll"] > 0.0


def test_event_cluster_bootstrap_is_paired_and_reproducible():
    labels = np.asarray([0, 1, 1, 0, 1, 0], dtype=np.int8)
    source_group_ids = np.asarray(["g1", "g1", "g1", "g1", "g2", "g2"])
    probabilities = {
        "satellite_only": np.asarray([0.4, 0.6, 0.6, 0.4, 0.6, 0.4]),
        "radar_only": np.asarray([0.3, 0.7, 0.7, 0.3, 0.7, 0.3]),
        "combined": np.asarray([0.2, 0.8, 0.8, 0.2, 0.8, 0.2]),
    }

    first = _cluster_bootstrap(
        labels,
        source_group_ids,
        probabilities,
        seed=17,
        repetitions=100,
        cluster_unit="source_group",
    )
    second = _cluster_bootstrap(
        labels,
        source_group_ids,
        probabilities,
        seed=17,
        repetitions=100,
        cluster_unit="source_group",
    )

    assert first == second
    assert first["unique_clusters"] == 2
    assert first["cluster_unit"] == "source_group"
    assert first["contrasts"]["combined_minus_radar_only"]["accuracy"]["mean"] == 0.0
