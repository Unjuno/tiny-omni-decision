from __future__ import annotations

import numpy as np
import pytest


def test_candidate_prompts_bind_task_species_and_option() -> None:
    pytest.importorskip("torch")
    from scripts.pretrained_reuse.train_snapshot_serengeti_cross_attention_patha import (
        candidate_prompt,
    )

    assert candidate_prompt("presence", "gazellethomsons", "yes") == (
        "Question: Is a Thomson's gazelle visible in these camera-trap images? "
        "Candidate answer: yes."
    )
    assert "How many zebra" in candidate_prompt("count", "zebra", "3")


def test_probability_metrics_include_species_macro_and_calibration() -> None:
    pytest.importorskip("torch")
    from scripts.pretrained_reuse.train_snapshot_serengeti_cross_attention_patha import (
        prediction_metrics,
    )

    rows = [
        {"species": "zebra", "options": ["no", "yes"], "target": "yes"},
        {"species": "buffalo", "options": ["no", "yes"], "target": "no"},
    ]
    result = prediction_metrics(rows, np.asarray([[0.1, 0.9], [0.9, 0.1]]))
    assert result["accuracy"] == 1.0
    assert result["macro_species_accuracy"] == 1.0
    assert result["nll"] < 0.11
    assert result["brier"] < 0.03
    assert result["ece"] > 0.0


def test_shared_gradient_cosine_detects_conflict() -> None:
    torch = pytest.importorskip("torch")
    from scripts.pretrained_reuse.train_snapshot_serengeti_cross_attention_patha import (
        shared_gradient_cosine,
    )

    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    loss_presence = parameter[0]
    loss_count = -parameter[0]
    assert shared_gradient_cosine(loss_presence, loss_count, [parameter]) == -1.0


def test_site_bootstrap_is_paired_seeded_and_has_explicit_delta_direction() -> None:
    pytest.importorskip("torch")
    from scripts.pretrained_reuse.train_snapshot_serengeti_cross_attention_patha import (
        paired_site_bootstrap,
    )

    rows = [
        {
            "site_id": "s1",
            "options": ["no", "yes"],
            "target": target,
        }
        for target in ("no", "yes")
    ] + [
        {
            "site_id": "s2",
            "options": ["no", "yes"],
            "target": target,
        }
        for target in ("yes", "no")
    ]
    a = np.tile(np.asarray([[0.9, 0.1]]), (4, 1))
    b = np.asarray([[0.9, 0.1], [0.1, 0.9], [0.1, 0.9], [0.9, 0.1]])
    first = paired_site_bootstrap(rows, a, b, repetitions=20)
    second = paired_site_bootstrap(rows, a, b, repetitions=20)
    assert first == second
    assert first["delta_direction"] == "condition_b_minus_condition_a"
    assert first["accuracy_delta_percentile_95"] == [0.5, 0.5]
