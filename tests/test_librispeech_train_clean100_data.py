from __future__ import annotations

import copy

import pytest

from scripts.pretrained_reuse.librispeech_train_clean100_data import (
    validate_frozen_task_splits,
    validate_saved_predictions,
)


def _fixture():
    corpus = [
        {"sample_id": "a", "split": "train", "speaker_id": "s1", "chapter_id": "c1",
         "audio_asset_id": "m-a", "normalized_text": "ALPHA ONE"},
        {"sample_id": "b", "split": "train", "speaker_id": "s2", "chapter_id": "c2",
         "audio_asset_id": "m-b", "normalized_text": "BETA TWO"},
        {"sample_id": "c", "split": "train", "speaker_id": "s3", "chapter_id": "c3",
         "audio_asset_id": "m-c", "normalized_text": "GAMMA THREE"},
        {"sample_id": "d", "split": "train", "speaker_id": "s4", "chapter_id": "c4",
         "audio_asset_id": "m-d", "normalized_text": "DELTA FOUR"},
        {"sample_id": "e", "split": "validation", "speaker_id": "s5", "chapter_id": "c5",
         "audio_asset_id": "m-e", "normalized_text": "EPSILON FIVE"},
        {"sample_id": "f", "split": "validation", "speaker_id": "s6", "chapter_id": "c6",
         "audio_asset_id": "m-f", "normalized_text": "ZETA SIX"},
        {"sample_id": "g", "split": "validation", "speaker_id": "s7", "chapter_id": "c7",
         "audio_asset_id": "m-g", "normalized_text": "ETA SEVEN"},
        {"sample_id": "h", "split": "validation", "speaker_id": "s8", "chapter_id": "c8",
         "audio_asset_id": "m-h", "normalized_text": "THETA EIGHT"},
    ]

    def example(sample, split, options, ids, target):
        row = next(x for x in corpus if x["sample_id"] == sample)
        return {
            "sample_id": sample,
            "speaker_id": row["speaker_id"],
            "chapter_id": row["chapter_id"],
            "target_text": row["normalized_text"],
            "target_index": target,
            "options_by_condition": {"hard_distractors": options, "random_distractors": options},
            "distractor_ids_by_condition": {"hard_distractors": ids, "random_distractors": ids},
        }

    return (
        corpus,
        [example("a", "train", ["BETA TWO", "ALPHA ONE", "GAMMA THREE", "DELTA FOUR"],
                 ["b", "c", "d"], 1)],
        [example("e", "validation", ["ZETA SIX", "EPSILON FIVE", "ETA SEVEN", "THETA EIGHT"],
                 ["f", "g", "h"], 1)],
    )


def test_frozen_librispeech_task_split_integrity_passes():
    corpus, train, validation = _fixture()
    result = validate_frozen_task_splits(corpus, train, validation)
    assert result["cross_split_speaker_overlap"] == 0
    assert result["cross_split_chapter_overlap"] == 0
    assert result["cross_split_audio_asset_overlap"] == 0
    assert result["cross_split_normalized_target_overlap"] == 0


@pytest.mark.parametrize("mutation", ["speaker", "content", "asset", "distractor", "target"])
def test_frozen_librispeech_task_split_fails_closed(mutation):
    corpus, train, validation = _fixture()
    corpus, train, validation = copy.deepcopy((corpus, train, validation))
    if mutation == "speaker":
        next(row for row in corpus if row["sample_id"] == "e")["speaker_id"] = "s1"
    elif mutation == "content":
        next(row for row in corpus if row["sample_id"] == "e")["normalized_text"] = "alpha one"
        validation[0]["target_text"] = "alpha one"
        validation[0]["options_by_condition"]["hard_distractors"][1] = "alpha one"
        validation[0]["options_by_condition"]["random_distractors"][1] = "alpha one"
    elif mutation == "asset":
        next(row for row in corpus if row["sample_id"] == "e")["audio_asset_id"] = "m-a"
    elif mutation == "distractor":
        validation[0]["distractor_ids_by_condition"]["hard_distractors"][0] = "b"
    else:
        train[0]["target_index"] = 0
    with pytest.raises(ValueError):
        validate_frozen_task_splits(corpus, train, validation)


def test_saved_predictions_require_exact_option_and_id_coverage():
    _corpus_rows, train, validation = _fixture()
    del train
    example = validation[0]
    predictions = []
    for arm in ("joint", "text_only"):
        for condition, options in example["options_by_condition"].items():
            predictions.append(
                {
                    "arm": arm,
                    "condition": condition,
                    "audio_file": "e.flac",
                    "target_index": 1,
                    "prediction_index": 1,
                    "options": options,
                    "probabilities": [0.1, 0.7, 0.1, 0.1],
                }
            )
    result = validate_saved_predictions(
        predictions, validation, arms=("joint", "text_only")
    )
    assert result["rows"] == 4
    assert result["duplicate_identity_rows"] == 0

    broken = copy.deepcopy(predictions)
    broken[0]["probabilities"] = [0.1, 0.7, 0.1, 0.2]
    with pytest.raises(ValueError, match="probabilities are malformed"):
        validate_saved_predictions(broken, validation, arms=("joint", "text_only"))
