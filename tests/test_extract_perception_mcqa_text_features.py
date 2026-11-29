import pytest

from scripts.extract_perception_mcqa_text_features import build_unique_text_pairs


def _row(sample_id, question, options):
    return {"sample_id": sample_id, "question": question, "options": options}


def test_unique_text_pair_cache_is_label_free_and_preserves_option_order():
    train = [_row("train:1", "Where is it?", ["left", "middle", "right"])]
    validation = [
        _row("valid:1", "Where is it?", ["right", "left", "middle"]),
        _row("valid:2", "What moved?", ["box", "ball", "cup"]),
    ]
    pairs, indices = build_unique_text_pairs(train, validation)
    assert pairs[:3] == [
        ("Where is it?", "left"),
        ("Where is it?", "middle"),
        ("Where is it?", "right"),
    ]
    assert indices["train"] == [[0, 1, 2]]
    assert indices["validation"][0] == [2, 0, 1]
    assert len(pairs) == 6


def test_unique_text_pair_builder_rejects_duplicate_ids_and_invalid_choices():
    with pytest.raises(ValueError, match="duplicate"):
        build_unique_text_pairs(
            [_row("same", "Question?", ["a", "b", "c"])] * 2,
            [_row("valid", "Question?", ["a", "b", "c"])],
        )
    with pytest.raises(ValueError, match="question/options"):
        build_unique_text_pairs([_row("train", "Question?", ["one", "two"])], [])
