import pytest

from scripts.pretrained_reuse.build_librispeech_exact_length_task import (
    build_split,
    verify_split_output,
)
from tiny_omni_decision.audio_hard_negatives import parse_cmudict

CMUDICT = """THE DH AH0
RED R EH1 D
BIRD B ER1 D
BLUE B L UW1
GREEN G R IY1 N
SMALL S M AO1 L
FISH F IH1 SH
SWIM S W IH1 M
FAST F AE1 S T
"""


def _row(sample_id, speaker, chapter, text, distractors, options):
    return {
        "sample_id": sample_id,
        "speaker_id": speaker,
        "chapter_id": chapter,
        "target_text": text,
        "target_index": 1,
        "options_by_condition": {
            "random_distractors": [text, "THE FISH SWIM", "THE FISH FAST", "THE FAST FISH"],
            "hard_distractors": options,
        },
        "distractor_ids_by_condition": {
            "random_distractors": ["r1", "r2", "r3"],
            "hard_distractors": distractors,
        },
    }


def test_build_split_adds_exact_length_choices_without_changing_old_conditions():
    rows = [
        _row(
            "a",
            "s1",
            "c1",
            "THE RED BIRD",
            ["b", "c", "d"],
            ["THE BLUE BIRD", "THE RED BIRD", "THE GREEN BIRD", "THE SMALL BIRD"],
        ),
        _row(
            "b",
            "s2",
            "c2",
            "THE BLUE BIRD",
            ["a", "c", "d"],
            ["THE RED BIRD", "THE BLUE BIRD", "THE GREEN BIRD", "THE SMALL BIRD"],
        ),
        _row(
            "c",
            "s3",
            "c3",
            "THE GREEN BIRD",
            ["a", "b", "d"],
            ["THE RED BIRD", "THE BLUE BIRD", "THE GREEN BIRD", "THE SMALL BIRD"],
        ),
        _row(
            "d",
            "s4",
            "c4",
            "THE SMALL BIRD",
            ["a", "b", "c"],
            ["THE RED BIRD", "THE BLUE BIRD", "THE GREEN BIRD", "THE SMALL BIRD"],
        ),
    ]
    result, summary = build_split(rows, parse_cmudict(CMUDICT))
    assert summary["status_counts"] == {"EXACT_WORDCOUNT": 4}
    assert verify_split_output(rows, result)["exact_wordcount_rows"] == 4
    assert len(result) == len(rows)
    for original, updated in zip(rows, result, strict=True):
        assert (
            updated["options_by_condition"]["hard_distractors"]
            == original["options_by_condition"]["hard_distractors"]
        )
        assert (
            updated["options_by_condition"]["random_distractors"]
            == original["options_by_condition"]["random_distractors"]
        )
        exact = updated["options_by_condition"]["exact_wordcount_hard"]
        assert exact[updated["target_index"]] == updated["target_text"]
        assert {len(choice.split()) for choice in exact} == {3}


def test_build_split_keeps_ineligible_rows_as_flagged_legacy_fallback():
    rows = [
        _row(
            "a",
            "s1",
            "c1",
            "THE RED BIRD",
            ["x", "y", "z"],
            ["THE FISH SWIM", "THE RED BIRD", "THE FISH FAST", "THE FAST FISH"],
        ),
        _row(
            "b",
            "s2",
            "c2",
            "THE BLUE BIRD",
            ["u", "v", "w"],
            ["THE FISH SWIM", "THE BLUE BIRD", "THE FISH FAST", "THE FAST FISH"],
        ),
    ]
    result, summary = build_split(rows, parse_cmudict(CMUDICT))
    assert summary["status_counts"] == {"LEGACY_HARD_FALLBACK": 2}
    assert verify_split_output(rows, result)["legacy_hard_fallback_rows"] == 2
    assert len(result) == 2
    for original, updated in zip(rows, result, strict=True):
        assert updated["exact_wordcount_status"] == "LEGACY_HARD_FALLBACK"
        assert (
            updated["options_by_condition"]["exact_wordcount_hard"]
            == original["options_by_condition"]["hard_distractors"]
        )


def test_output_verifier_rejects_changes_to_legacy_conditions():
    rows = [
        _row(
            "a",
            "s1",
            "c1",
            "THE RED BIRD",
            ["x", "y", "z"],
            ["THE FISH SWIM", "THE RED BIRD", "THE FISH FAST", "THE FAST FISH"],
        ),
        _row(
            "b",
            "s2",
            "c2",
            "THE BLUE BIRD",
            ["u", "v", "w"],
            ["THE FISH SWIM", "THE BLUE BIRD", "THE FISH FAST", "THE FAST FISH"],
        ),
    ]
    generated, _ = build_split(rows, parse_cmudict(CMUDICT))
    generated[0]["options_by_condition"]["hard_distractors"][0] = "ALTERED"
    with pytest.raises(ValueError, match="modified a frozen baseline"):
        verify_split_output(rows, generated)
