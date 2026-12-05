from __future__ import annotations

import pytest

from scripts import prepare_librispeech_multitask_decision as prepare_librispeech
from scripts.audit_librispeech_train360_data_integrity import (
    _UnionFind,
    condition_metrics,
    cross_split_option_metrics,
    normalize,
)


def _row(sample_id: str, target_index: int, speaker: str, shared: str) -> dict:
    target = f"spoken sentence {sample_id}"
    options = [f"wrong {sample_id} {index}" for index in range(4)]
    shared_index = 1 if target_index != 1 else 2
    options[shared_index] = shared
    options[target_index] = target
    choice_ids = [f"{sample_id}-candidate-{index}" for index in range(4)]
    choice_ids[target_index] = sample_id
    return {
        "sample_id": sample_id,
        "speaker_id": speaker,
        "chapter_id": f"chapter-{speaker}",
        "target_text": target,
        "target_index": target_index,
        "media_sha256": f"hash-{sample_id}",
        "options_by_condition": {"hard": options, "random": options.copy()},
        "choice_sample_ids_by_condition": {
            "hard": choice_ids,
            "random": choice_ids.copy(),
        },
    }


def test_normalize_is_whitespace_and_case_stable() -> None:
    assert normalize("  A  spoken\n sentence ") == "A SPOKEN SENTENCE"


def test_position_and_length_metrics_use_supplied_target_index() -> None:
    rows = [
        _row(f"id-{index}", index % 4, f"speaker-{index}", f"shared-{index}")
        for index in range(8)
    ]
    metrics = condition_metrics(rows, "hard")
    assert metrics["count"] == 8
    assert metrics["target_position_counts_0_to_3"] == [2, 2, 2, 2]
    assert metrics["majority_position_baseline_accuracy"] == 0.25


def test_condition_metrics_rejects_target_position_mismatch() -> None:
    row = _row("one", 0, "speaker", "shared")
    row["options_by_condition"]["hard"][0] = "not the target"
    with pytest.raises(ValueError, match="target position mismatch"):
        condition_metrics([row], "hard")


def test_union_find_merges_shared_text_and_speaker_groups() -> None:
    union = _UnionFind(4)
    union.union(0, 1)
    union.union(2, 3)
    union.union(1, 2)
    assert len({union.find(index) for index in range(4)}) == 1


def test_candidate_reuse_joins_validation_dependence_proxy() -> None:
    rows = [
        _row("id-0", 0, "speaker-0", "shared distractor"),
        _row("id-1", 1, "speaker-1", "shared distractor"),
        _row("id-2", 2, "speaker-2", "unique distractor"),
    ]
    metrics = condition_metrics(rows, "hard")
    reuse = metrics["candidate_text_reuse"]
    assert reuse["texts_appearing_in_multiple_rows"] == 1
    assert reuse["speaker_or_option_text_dependency_components"] == 2
    assert reuse["largest_speaker_or_option_text_component"] == 2


def test_candidate_donor_ids_reconstruct_only_from_unique_target_text() -> None:
    rows = [
        _row("id-0", 0, "speaker-0", "shared-0"),
        _row("id-1", 1, "speaker-1", "shared-1"),
        _row("id-2", 2, "speaker-2", "shared-2"),
    ]
    rows[0]["options_by_condition"]["hard"][1] = rows[1]["target_text"]
    rows[2]["options_by_condition"]["hard"][0] = rows[1]["target_text"]
    metrics = condition_metrics(rows, "hard")
    donors = metrics["source_id_reuse_reconstructed_from_unique_target_texts"]
    assert donors["distractor_mentions_mapped_to_target_sample_ids"] == 2
    assert donors["mapped_distractor_sample_ids_reused_across_rows"] == 1
    assert donors["maximum_rows_reusing_one_mapped_distractor_sample"] == 2


def test_cross_split_option_audit_detects_opposite_split_target_leakage() -> None:
    train = _row("train", 0, "train-speaker", "train-shared")
    validation = _row("validation", 0, "validation-speaker", "validation-shared")
    train["options_by_condition"]["hard"][1] = validation["target_text"]
    validation["options_by_condition"]["hard"][1] = train["target_text"]

    metrics = cross_split_option_metrics([train], [validation], "hard")

    assert metrics["validation_distractor_mentions_matching_train_target_transcripts"] == 1
    assert metrics["unique_validation_distractors_matching_train_targets"] == 1
    assert metrics["train_distractor_mentions_matching_validation_target_transcripts"] == 1
    assert metrics["unique_train_distractors_matching_validation_targets"] == 1


def test_cross_split_source_id_audit_detects_donor_leakage() -> None:
    train = _row("train", 0, "train-speaker", "train-shared")
    validation = _row("validation", 0, "validation-speaker", "validation-shared")
    train["choice_sample_ids_by_condition"]["hard"][1] = "validation"
    validation["choice_sample_ids_by_condition"]["hard"][1] = "train"

    metrics = cross_split_option_metrics([train], [validation], "hard")

    assert metrics["choice_source_id_audit_status"] == "complete"
    assert metrics["train_choice_source_id_rows_with_complete_metadata"] == 1
    assert metrics["validation_choice_source_id_rows_with_complete_metadata"] == 1
    assert metrics["unique_choice_source_ids_shared_across_splits"] == 2
    assert metrics["validation_distractor_mentions_matching_train_target_source_ids"] == 1
    assert metrics["train_distractor_mentions_matching_validation_target_source_ids"] == 1


def test_cross_split_source_id_audit_rejects_wrong_target_identity() -> None:
    train = _row("train", 2, "train-speaker", "train-shared")
    validation = _row("validation", 0, "validation-speaker", "validation-shared")
    train["choice_sample_ids_by_condition"]["hard"][2] = "not-train"

    with pytest.raises(ValueError, match="target source ID mismatch"):
        cross_split_option_metrics([train], [validation], "hard")


def test_cross_split_source_id_audit_marks_legacy_metadata_unavailable() -> None:
    train = _row("train", 0, "train-speaker", "train-shared")
    validation = _row("validation", 0, "validation-speaker", "validation-shared")
    train.pop("choice_sample_ids_by_condition")
    validation.pop("choice_sample_ids_by_condition")

    metrics = cross_split_option_metrics([train], [validation], "hard")

    assert metrics["choice_source_id_audit_status"] == "incomplete_or_unavailable"
    assert metrics["choice_source_id_rows_with_complete_metadata"] == 0
    assert metrics["train_choice_source_id_rows_with_complete_metadata"] == 0
    assert metrics["validation_choice_source_id_rows_with_complete_metadata"] == 0
    assert metrics["choice_source_id_rows_expected"] == 2


def test_librispeech_builder_preserves_choice_source_ids(monkeypatch) -> None:
    variants = (
        "ALPHA",
        "BRAVO",
        "CHARLIE",
        "DELTA",
        "ECHO",
        "FOXTROT",
        "GOLF",
        "HOTEL",
        "INDIA",
        "JULIET",
    )
    rows = [
        {
            "sample_id": f"speaker-{index}-chapter-{index}-utt-{index}",
            "speaker_id": f"speaker-{index}",
            "chapter_id": f"chapter-{index}",
            "text": f"spoken transcript number {variants[index]}",
            "phonemes": ["S", "P", "OW", "K", "AH", "N", str(index)],
            "media_path": f"audio/{index}.flac",
            "media_sha256": f"audio-hash-{index}",
            "duration_seconds": 1.0,
        }
        for index in range(10)
    ]

    def choose_three_hard(target, candidates, *, count):
        assert count == 3
        return [
            candidate
            for candidate in candidates
            if candidate.sample_id != target.sample_id
        ][:3]

    monkeypatch.setattr(prepare_librispeech, "find_hard_distractors", choose_three_hard)
    examples, _ = prepare_librispeech.make_split_examples(
        rows, seed=17, target_limit=10, candidate_pool_limit=10
    )
    text_by_id = {row["sample_id"]: row["text"] for row in rows}

    assert examples
    for example in examples:
        for condition in ("hard", "random"):
            choice_ids = example["choice_sample_ids_by_condition"][condition]
            choices = example["options_by_condition"][condition]
            assert len(choice_ids) == len(choices) == 4
            assert choice_ids[example["target_index"]] == example["sample_id"]
            assert [text_by_id[sample_id] for sample_id in choice_ids] == choices
