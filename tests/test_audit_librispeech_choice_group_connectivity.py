from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_librispeech_choice_group_connectivity import (
    connectivity,
    identity,
)


def _row(sample_id: str, hard: list[str], random: list[str]) -> dict[str, object]:
    return {
        "id": sample_id,
        "distractors_by_condition": {
            "hard_distractors": [{"sample_id": item} for item in hard],
            "random_distractors": [{"sample_id": item} for item in random],
        },
    }


def test_connectivity_joins_questions_through_reused_donor_speaker() -> None:
    rows = [
        _row(
            "1-10-1.flac",
            ["2-20-1.flac", "3-30-1.flac", "4-40-1.flac"],
            ["21-210-1.flac", "22-220-1.flac", "23-230-1.flac"],
        ),
        _row(
            "8-80-1.flac",
            ["2-21-1.flac", "12-20-1.flac", "13-130-1.flac"],
            ["24-240-1.flac", "25-250-1.flac", "26-260-1.flac"],
        ),
        _row(
            "9-90-1.flac",
            ["14-140-1.flac", "15-150-1.flac", "16-160-1.flac"],
            ["27-270-1.flac", "28-280-1.flac", "29-290-1.flac"],
        ),
    ]

    speaker = connectivity(rows, ("hard_distractors",), "speaker")
    chapter = connectivity(rows, ("hard_distractors",), "chapter")

    assert speaker["connected_component_count"] == 2
    assert speaker["largest_component_questions"] == 2
    assert speaker["max_questions_per_source_group"] == 2
    # Chapter identity is the speaker/chapter pair: a repeated chapter number
    # under another speaker is not treated as the same source chapter.
    assert chapter["connected_component_count"] == 3
    assert chapter["largest_component_questions"] == 1


def test_connectivity_can_include_both_choice_banks() -> None:
    rows = [
        _row(
            "1-10-1.flac",
            ["2-20-1.flac", "3-30-1.flac", "4-40-1.flac"],
            ["5-50-1.flac", "6-60-1.flac", "7-70-1.flac"],
        ),
        _row(
            "8-80-1.flac",
            ["11-110-1.flac", "12-120-1.flac", "13-130-1.flac"],
            ["2-21-1.flac", "14-140-1.flac", "15-150-1.flac"],
        ),
    ]

    result = connectivity(
        rows,
        ("hard_distractors", "random_distractors"),
        "speaker",
    )

    assert result["connected_component_count"] == 1
    assert result["largest_component_questions"] == 2


@pytest.mark.parametrize("sample_id", ["bad.flac", "1-2.flac", "1--3.flac"])
def test_identity_rejects_invalid_librispeech_ids(sample_id: str) -> None:
    with pytest.raises(ValueError, match="invalid LibriSpeech sample ID"):
        identity(sample_id)


def test_connectivity_rejects_empty_cohort() -> None:
    with pytest.raises(ValueError, match="cohort must not be empty"):
        connectivity([], ("hard_distractors",), "speaker")
