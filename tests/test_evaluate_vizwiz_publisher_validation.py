from __future__ import annotations

import pytest

from scripts.evaluate_vizwiz_publisher_validation import (
    _question_strata,
    validate_encoder_reference_metadata,
)


def _row(question: str, answerable: int, answer_type: str = "other") -> dict:
    return {
        "answer_type": answer_type,
        "answerable": answerable,
        "answers": [
            {
                "answer": "object" if answerable else "unanswerable",
                "answer_confidence": "yes",
            }
            for _ in range(10)
        ],
        "image": f"{question}.jpg",
        "question": question,
    }


def test_external_metrics_separate_train_development_and_unseen_questions() -> None:
    train = [_row("seen train", 1)]
    development = [_row("seen dev", 0)]
    rows = [_row("seen train", 1), _row("seen dev", 0), _row("new question", 1)]
    strata = _question_strata(rows, train, development)

    assert [int(mask.sum()) for mask in strata.values()] == [1, 1, 1]
    assert strata["train_question_seen"].tolist() == [True, False, False]
    assert strata["development_question_seen_only"].tolist() == [False, True, False]
    assert strata["question_unseen_in_train_and_development"].tolist() == [
        False,
        False,
        True,
    ]


def test_encoder_reference_metadata_pins_all_component_hashes() -> None:
    dino_components = {"config.json": "dino-config-hash"}
    text_components = {"tokenizer.json": "text-tokenizer-hash"}
    metadata = {
        "dino": {
            "repo": "facebook/dinov2-small",
            "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
            "weights_sha256": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
            "non_weight_file_sha256": dino_components,
        },
        "text": {
            "repo": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
            "revision": "262ae02f29173eec1c250f90804dc7edc677dcff",
            "weights_sha256": "56b89067a4e60362f498f39b7067020911618fad37d64fa23a5f959a04fd4080",
            "non_weight_file_sha256": text_components,
        },
    }

    validate_encoder_reference_metadata(metadata, dino_components, text_components)

    with pytest.raises(ValueError, match="processor/config"):
        validate_encoder_reference_metadata(
            metadata, {"config.json": "changed"}, text_components
        )
