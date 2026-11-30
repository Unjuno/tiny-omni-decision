from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from scripts.pretrained_reuse.evaluate_fleurs_oov_reference_checkpoint import (  # noqa: E402
    score_checkpoint,
)
from tiny_omni_decision.audio_runtime import (  # noqa: E402
    PAIR_FEATURE_SIZE,
    READOUT_HIDDEN_SIZE,
)
from tiny_omni_decision.dataset import sha256_file  # noqa: E402
from tiny_omni_decision.decision import FrozenFeatureCandidateScorer  # noqa: E402


def test_reference_checkpoint_scoring_is_inference_only_and_grouped_once(tmp_path):
    model = FrozenFeatureCandidateScorer(PAIR_FEATURE_SIZE, READOUT_HIDDEN_SIZE)
    checkpoint = tmp_path / "reference.pt"
    torch.save(model.state_dict(), checkpoint)
    checkpoint_hash_before = sha256_file(checkpoint)
    features = torch.zeros((3, 4, PAIR_FEATURE_SIZE))
    rows = {
        condition: {
            "features": features,
            "targets": torch.tensor([0, 0, 1]),
            "group_ids": torch.tensor([10, 10, 11]),
        }
        for condition in ("random", "lexical_length_hard")
    }
    logits, grouped = score_checkpoint(checkpoint, rows, torch.device("cpu"))

    assert set(logits) == {"random", "lexical_length_hard"}
    assert grouped["random"]["metrics"]["n"] == 2
    assert grouped["lexical_length_hard"]["metrics"]["n"] == 2
    assert all(
        values.shape == (3, 4) and torch.isfinite(torch.from_numpy(values)).all()
        for values in logits.values()
    )
    assert sha256_file(checkpoint) == checkpoint_hash_before
