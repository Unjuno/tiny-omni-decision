from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.pretrained_reuse.fit_fleurs_transcript_patha import (  # noqa: E402
    _aggregate_groups,
    extract_audio_features,
)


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


def test_audio_extraction_rejects_unpinned_archive_source_split_before_file_access(tmp_path):
    with pytest.raises(ValueError, match="unsupported audio archive source split"):
        extract_audio_features(
            tmp_path / "does-not-exist.tar.gz",
            "dev",
            {},
            encoder=None,
            processor=None,
            device=torch.device("cpu"),
            archive_source_split="untrusted",
        )
