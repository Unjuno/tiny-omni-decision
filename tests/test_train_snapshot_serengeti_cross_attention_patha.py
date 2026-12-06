from __future__ import annotations

import numpy as np
import torch

from scripts.pretrained_reuse.train_snapshot_serengeti_cross_attention_patha import (
    candidate_prompt,
    prediction_metrics,
    shared_gradient_cosine,
)


def test_candidate_prompts_bind_task_species_and_option() -> None:
    assert candidate_prompt("presence", "gazellethomsons", "yes") == (
        "Question: Is a Thomson's gazelle visible in these camera-trap images? "
        "Candidate answer: yes."
    )
    assert "How many zebra" in candidate_prompt("count", "zebra", "3")


def test_probability_metrics_include_species_macro_and_calibration() -> None:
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
    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    loss_presence = parameter[0]
    loss_count = -parameter[0]
    assert shared_gradient_cosine(loss_presence, loss_count, [parameter]) == -1.0
