from __future__ import annotations

import pytest

from scripts.pretrained_reuse.preflight_fleurs_oov_transcript_choices import build_manifest
from tiny_omni_decision.audio_hard_negatives import parse_cmudict


def _rows(sentence_id: int, text: str) -> list[dict[str, str | int]]:
    return [
        {
            "sentence_id": sentence_id,
            "transcription": text,
            "file_name": f"{sentence_id}-a.wav",
            "num_samples": 16_000,
            "gender": "female",
        }
    ]


def _fixture():
    common_words = "REPORTS THAT THE BRIGHT ORANGE FOX RUNS QUIETLY TODAY".split()
    cmudict = "\n".join(f"{word} AH0" for word in common_words)
    pronunciations = parse_cmudict(cmudict)
    train_rows = []
    known_texts = [
        "the bright orange fox reports that the bright orange fox runs quietly today",
        "the orange bright fox reports that the bright orange fox runs quietly today",
        "the bright orange fox reports that the orange bright fox runs quietly today",
        "the bright orange fox reports that the bright orange fox runs today quietly",
    ]
    for sentence_id, text in enumerate(known_texts, start=1):
        train_rows.extend(_rows(sentence_id, text))
    train_rows.extend(
        _rows(5, "the bright orange fox reports that the bright orange fox quietly runs today")
    )
    for sentence_id, suffix in zip(range(100, 116), "abcdefghijklmnop", strict=True):
        train_rows.extend(
            _rows(
                sentence_id,
                f"unlistedword{suffix} reports that the bright orange fox runs quietly today",
            )
        )
    prior = {
        "candidate_source_pools": {
            "train_fit_target_and_negative_group_ids": [1, 2, 3, 4],
            "dev_negative_group_ids_held_out_from_fit": [5],
        }
    }
    return train_rows, prior, pronunciations


def test_oov_manifest_is_deterministic_and_group_content_disjoint():
    train_rows, prior, pronunciations = _fixture()

    first = build_manifest(train_rows, prior, pronunciations)
    second = build_manifest(train_rows, prior, pronunciations)

    assert first == second
    assert first["group_counts"]["previously_unused_oov_groups"] == 16
    assert first["group_counts"]["eligible_examples_by_source_group"] == {
        "train": 8,
        "dev": 8,
    }
    assert first["source_constraints"]["fit_dev_source_group_overlap"] == 0
    assert first["source_constraints"]["fit_dev_audio_filename_overlap"] == 0
    assert first["source_constraints"]["fit_dev_normalized_option_content_overlap"] == 0
    assert first["conditions"] == ["random", "lexical_length_hard"]
    assert first["negative_policy"]["phoneme_similarity_claimed"] is False
    assert all(
        len(row["options_by_condition"]["lexical_length_hard"]) == 4
        for row in first["examples"]["dev"]
    )


def test_oov_manifest_rejects_normalized_fit_dev_content_overlap():
    train_rows, prior, pronunciations = _fixture()
    train_rows.extend(
        _rows(200, "unlistedworda reports that the bright orange fox runs quietly today")
    )

    with pytest.raises(ValueError, match="duplicate normalized transcript content"):
        build_manifest(train_rows, prior, pronunciations)
