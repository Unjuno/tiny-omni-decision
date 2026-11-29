from tiny_omni_decision.mcqa_integrity import split_unique_choice_rows


def _row(sample_id, options):
    return {"sample_id": sample_id, "video_id": "video-1", "options": options, "target": 0}


def test_duplicate_normalized_options_are_reported_and_rows_are_not_mutated():
    valid = _row("valid", ["left", "middle", "right"])
    invalid = _row("duplicate", ["Left!", " left ", "right"])
    original_options = invalid["options"].copy()

    eligible, excluded = split_unique_choice_rows([valid, invalid])

    assert eligible == [valid]
    assert excluded == [
        {
            "sample_id": "duplicate",
            "video_id": "video-1",
            "reason": "duplicate_choices_after_nfkc_casefold_token_normalization",
            "duplicate_option_groups": [[0, 1]],
        }
    ]
    assert invalid["options"] == original_options


def test_unique_choice_filter_rejects_empty_options_and_all_invalid_rows():
    import pytest

    with pytest.raises(ValueError, match="empty normalized option"):
        split_unique_choice_rows([_row("empty", ["left", "", "right"])])
    with pytest.raises(ValueError, match="no eligible rows"):
        split_unique_choice_rows([_row("duplicate", ["same", "SAME", "other"])])
