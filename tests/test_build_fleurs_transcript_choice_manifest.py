from __future__ import annotations

import pytest

from scripts.pretrained_reuse.build_fleurs_transcript_choice_manifest import build_manifest
from tiny_omni_decision.audio_hard_negatives import parse_cmudict

CMUDICT = """;;; tiny test dictionary
A AH0
BAT B AE1 T
CAT K AE1 T
DOG D AO1 G
FAST F AE1 S T
FOG F AO1 G
HAT HH AE1 T
HERE HH IH1 R
LOG L AO1 G
MAT M AE1 T
RAT R AE1 T
RED R EH1 D
RUNS R AH1 N Z
SAT S AE1 T
SEES S IY1 Z
THE DH AH0
WALKS W AO1 K S
"""


def _row(sentence_id: int, transcript: str, *, suffix: str = "a") -> dict:
    return {
        "sentence_id": sentence_id,
        "file_name": f"{sentence_id}_{suffix}.wav",
        "transcription": transcript,
        "num_samples": 16_000 * 9,
        "gender": "FEMALE",
    }


def _corpus():
    nouns = ("cat", "dog", "rat", "bat", "hat", "mat", "log", "fog")
    pairs = [(subject, obj) for subject in nouns for obj in nouns if subject != obj]
    train_texts = [f"The {subject} sees a red {obj} fast here" for subject, obj in pairs[:40]]
    train = [_row(index + 1, text) for index, text in enumerate(train_texts)]
    # Multiple recordings of one sentence must share one task/option set.
    train.append(_row(1, train_texts[0], suffix="b"))
    dev = [
        _row(101 + index, f"The {subject} sees a red {obj} here fast")
        for index, (subject, obj) in enumerate(pairs[:10])
    ]
    return train, dev


def test_manifest_groups_audio_and_freezes_balanced_hard_and_random_choices():
    train, dev = _corpus()
    result = build_manifest(train, dev, parse_cmudict(CMUDICT), seed=17)

    train_examples = result["examples"]["train"]
    repeated = [example for example in train_examples if example["sentence_id"] == 1]
    assert len(repeated) == 2
    assert repeated[0]["target_index"] == repeated[1]["target_index"]
    assert repeated[0]["options_by_condition"] == repeated[1]["options_by_condition"]
    assert all(len(options) == 4 for options in repeated[0]["options_by_condition"].values())

    counts = result["target_option_position_balanced_by_sentence_group"]
    for split in ("train", "dev"):
        group_counts = list(counts[split].values())
        assert max(group_counts) - min(group_counts) <= 1

    for _split, examples in result["examples"].items():
        assert all(len(example["options_by_condition"]) == 2 for example in examples)
        for example in examples:
            for condition, options in example["options_by_condition"].items():
                assert len(options) == 4
                assert len({option.casefold() for option in options}) == 4
                assert options[example["target_index"]] == example["target_text"]
                assert len(example["distractors"][condition]) == 3
                assert all(
                    item["word_count"] == len(example["target_text"].split())
                    for item in example["distractors"][condition]
                )

    fit_ids = set(result["candidate_source_pools"]["train_fit_target_and_negative_group_ids"])
    reserved_ids = set(result["candidate_source_pools"]["dev_negative_group_ids_held_out_from_fit"])
    assert fit_ids.isdisjoint(reserved_ids)
    assert {example["sentence_id"] for example in result["examples"]["train"]} <= fit_ids
    assert all(
        item["sentence_id"] in reserved_ids
        for example in result["examples"]["dev"]
        for condition in result["conditions"]
        for item in example["distractors"][condition]
    )

    assert result["source_constraints"]["cross_split_sentence_id_overlap"] == 0
    assert result["source_constraints"]["cross_split_normalized_transcript_overlap"] == 0
    assert result["source_constraints"]["dev_target_novelty_shortcut"].startswith("blocked")
    assert result["source_constraints"]["fit_train_vs_dev_option_normalized_text_overlap"] == 0
    assert result["source_constraints"]["fleurs_test_read_or_downloaded"] is False
    assert (
        result["hardness_summary"]["dev"]["phoneme_lexical_length_hard"]["mean_phoneme_similarity"]
        > result["hardness_summary"]["dev"]["random"]["mean_phoneme_similarity"]
    )
    assert result["hardness_summary"]["dev"]["random"]["distractors"] == 3 * 10
    for condition in ("random", "phoneme_lexical_length_hard"):
        baselines = result["metadata_only_baselines"]["dev"][condition]
        assert baselines["sentence_groups"] == 10
        assert baselines["uniform_chance_accuracy"] == 0.25
        assert all(
            0.0 <= accuracy <= 1.0 for accuracy in baselines["heuristic_expected_accuracy"].values()
        )


def test_manifest_fails_closed_on_sentence_or_content_overlap():
    train, dev = _corpus()
    dev[0]["sentence_id"] = train[0]["sentence_id"]
    with pytest.raises(ValueError, match="sentence groups cross"):
        build_manifest(train, dev, parse_cmudict(CMUDICT), seed=17)

    train, dev = _corpus()
    dev[0]["transcription"] = train[0]["transcription"].upper()
    with pytest.raises(ValueError, match="normalized transcript content crosses"):
        build_manifest(train, dev, parse_cmudict(CMUDICT), seed=17)

    train, dev = _corpus()
    dev[0]["file_name"] = train[0]["file_name"]
    with pytest.raises(ValueError, match="audio filenames cross"):
        build_manifest(train, dev, parse_cmudict(CMUDICT), seed=17)


def test_manifest_requires_three_hard_distractors_and_counts_oov_groups():
    train = [_row(1, "The cat sees a red dog"), _row(2, "The cat sees a red fog")]
    dev = [
        _row(101, "The cat sees a red mat"),
        _row(102, "The cat sees a red quokka"),
    ]
    result = build_manifest(train, dev, parse_cmudict(CMUDICT), seed=17)

    assert result["group_counts"]["excluded_no_three_hard_negatives"]["dev"] == 1
    assert result["group_counts"]["excluded_oov_groups"]["dev"] == 1
    assert result["examples"]["dev"] == []
