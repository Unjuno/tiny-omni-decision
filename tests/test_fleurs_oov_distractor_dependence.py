from __future__ import annotations

import numpy as np

from scripts.pretrained_reuse.audit_fleurs_oov_distractor_dependence import (
    clustered_paired_bootstrap,
    shared_distractor_components,
)


def _example(group: int, random_source: int, hard_source: int) -> dict:
    return {
        "sentence_id": group,
        "distractors": {
            "random": [{"sentence_id": random_source}],
            "lexical_length_hard": [{"sentence_id": hard_source}],
        },
    }


def test_shared_distractor_components_join_across_both_conditions() -> None:
    examples = [
        _example(1, 90, 91),
        _example(2, 90, 92),
        _example(3, 93, 92),
        _example(4, 94, 95),
    ]

    assert shared_distractor_components(
        examples, ["random", "lexical_length_hard"]
    ) == [[1, 2, 3], [4]]


def test_cluster_bootstrap_is_paired_and_seed_deterministic() -> None:
    probs = np.asarray(
        [
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.1, 0.1, 0.1, 0.7],
        ]
    )
    weaker = np.asarray(
        [
            [0.4, 0.2, 0.2, 0.2],
            [0.2, 0.4, 0.2, 0.2],
            [0.2, 0.2, 0.4, 0.2],
            [0.2, 0.2, 0.2, 0.4],
        ]
    )
    grouped = {
        arm: {
            "random": {
                group: {"probabilities": row, "target": group - 1}
                for group, row in enumerate(matrix, start=1)
            }
        }
        for arm, matrix in (("joint", probs), ("text", weaker))
    }
    kwargs = {
        "conditions": ["random"],
        "comparisons": {"joint_minus_text": ("joint", "text")},
        "replicates": 100,
        "seed": 17,
    }

    first = clustered_paired_bootstrap(grouped, [[1, 2], [3], [4]], **kwargs)
    second = clustered_paired_bootstrap(grouped, [[1, 2], [3], [4]], **kwargs)

    assert first == second
    assert first["random"]["joint_minus_text"]["replicates"] == 100
    assert (
        first["random"]["joint_minus_text"]["observed_left_minus_right"]["nll"] < 0
    )
