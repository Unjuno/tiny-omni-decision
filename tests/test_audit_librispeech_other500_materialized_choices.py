from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_librispeech_other500_materialized_choices import (
    audit_examples,
)


def _label(value: int) -> str:
    return chr(65 + value // 26) + chr(65 + value % 26)


def _row(target_num: int, donor_start: int):
    target_id = f"{target_num}-{target_num * 10}-0000.flac"
    target_text = f"TARGET TEXT {_label(target_num)}"
    hard = [f"HARD TEXT {_label(donor_start + index)}" for index in range(3)]
    random = [f"RANDOM TEXT {_label(donor_start + index + 10)}" for index in range(3)]
    hard_ids = [f"{donor_start + index}-{donor_start * 10 + index}-0000.flac" for index in range(3)]
    random_ids = [
        f"{donor_start + index + 10}-{donor_start * 10 + index + 10}-0000.flac"
        for index in range(3)
    ]
    return (
        {
            "id": target_id,
            "speaker_id": str(target_num),
            "chapter_id": str(target_num * 10),
            "text": target_text,
            "target_index": 2,
            "options_by_condition": {
                "hard_distractors": [hard[0], hard[1], target_text, hard[2]],
                "random_distractors": [random[0], random[1], target_text, random[2]],
            },
            "distractors_by_condition": {
                "hard_distractors": [{"sample_id": sample_id} for sample_id in hard_ids],
                "random_distractors": [
                    {"sample_id": sample_id} for sample_id in random_ids
                ],
            },
        },
        {
            target_id: target_text,
            **dict(zip(hard_ids, hard, strict=True)),
            **dict(zip(random_ids, random, strict=True)),
        },
    )


def test_audit_accepts_source_matched_unique_paired_choices():
    first, first_texts = _row(1, 20)
    second, second_texts = _row(2, 40)

    result = audit_examples([first, second], {**first_texts, **second_texts})

    assert result["count"] == 2
    assert result["unique_target_speakers"] == 2
    assert result["conditions"]["hard_distractors"]["donor_rows"] == 6
    assert result["conditions"]["random_distractors"]["source_transcript_mismatches"] == 0


def test_audit_rejects_candidate_text_that_disagrees_with_source_transcript():
    row, transcripts = _row(1, 20)
    transcripts[row["distractors_by_condition"]["hard_distractors"][0]["sample_id"]] = (
        "DIFFERENT SOURCE TEXT"
    )

    with pytest.raises(ValueError):
        audit_examples([row], transcripts)


def test_audit_rejects_duplicate_normalized_options():
    row, transcripts = _row(1, 20)
    row["options_by_condition"]["hard_distractors"][0] = row["options_by_condition"][
        "hard_distractors"
    ][1].lower()
    transcripts[row["distractors_by_condition"]["hard_distractors"][0]["sample_id"]] = (
        row["options_by_condition"]["hard_distractors"][1]
    )

    with pytest.raises(ValueError):
        audit_examples([row], transcripts)
