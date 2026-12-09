import pytest

from scripts.pretrained_reuse.prepare_librispeech_other500_audio_eval import (
    _metric_values,
    build_paired_examples,
)
from tiny_omni_decision.audio_hard_negatives import make_transcript_record


def _record(sample_id: str, speaker_id: str, chapter_id: str, suffix: str):
    text = f"HELLO WORLD {suffix} FRIEND"
    pronunciations = {word: tuple(word) for word in text.split()}
    return make_transcript_record(sample_id, speaker_id, chapter_id, text, pronunciations)


def _fixture():
    targets = [
        _record("1-10-0000.flac", "1", "10", "TARGETONE"),
        _record("5-50-0000.flac", "5", "50", "TARGETTWO"),
    ]
    hard_donors = [
        _record(f"{speaker}-{chapter}-0000.flac", str(speaker), str(chapter), suffix)
        for speaker, chapter, suffix in [
            (2, 20, "HARDONE"),
            (3, 30, "HARDTWO"),
            (4, 40, "HARDTHREE"),
            (6, 60, "HARDFOUR"),
            (7, 70, "HARDFIVE"),
            (8, 80, "HARDSIX"),
        ]
    ]
    random_donors = [
        _record(f"{speaker}-{chapter}-0000.flac", str(speaker), str(chapter), suffix)
        for speaker, chapter, suffix in [
            (9, 90, "RANDONE"),
            (10, 100, "RANDTWO"),
            (11, 110, "RANDTHREE"),
            (12, 120, "RANDFOUR"),
            (13, 130, "RANDFIVE"),
            (14, 140, "RANDSIX"),
        ]
    ]
    records = [*targets, *hard_donors, *random_donors]
    queries = []
    for target, donors, correct_index in (
        (targets[0], hard_donors[:3], 1),
        (targets[1], hard_donors[3:], 2),
    ):
        options = [donor.sample_id for donor in donors]
        options.insert(correct_index, target.sample_id)
        queries.append(
            {
                "target_id": target.sample_id,
                "correct_index": correct_index,
                "option_ids": options,
                "distractor_metrics": [
                    {"sample_id": donor.sample_id, **_metric_values(target, donor)}
                    for donor in donors
                ],
            }
        )
    audio = {
        target.sample_id: {
            "relative_path": f"audio/{target.sample_id}",
            "sha256": f"hash-{target.sample_id}",
            "duration_seconds": 1.0,
        }
        for target in targets
    }
    return records, audio, queries


def test_paired_options_keep_same_target_position_and_unique_donors():
    records, audio, queries = _fixture()
    examples = build_paired_examples(records, audio, queries)

    assert len(examples) == 2
    assert [row["target_index"] for row in examples] == [1, 2]
    random_ids = [
        item["sample_id"]
        for row in examples
        for item in row["distractors_by_condition"]["random_distractors"]
    ]
    hard_ids = [
        item["sample_id"]
        for row in examples
        for item in row["distractors_by_condition"]["hard_distractors"]
    ]
    target_ids = {row["id"] for row in examples}
    assert len(set(random_ids)) == 6
    assert len(set(hard_ids)) == 6
    assert not (set(random_ids) & (set(hard_ids) | target_ids))
    for row in examples:
        for condition in ("random_distractors", "hard_distractors"):
            options = row["options_by_condition"][condition]
            assert len(options) == len(set(options)) == 4
            assert options[row["target_index"]] == row["text"]


def test_paired_option_builder_rejects_missing_audio_or_repeated_targets():
    records, audio, queries = _fixture()
    with pytest.raises(ValueError, match="audio"):
        build_paired_examples(records, {}, queries)

    duplicate_queries = [*queries, queries[0]]
    with pytest.raises(ValueError, match="unique"):
        build_paired_examples(records, audio, duplicate_queries)
