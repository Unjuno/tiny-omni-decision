from scripts.pretrained_reuse.preflight_librispeech_other500_choice_support import (
    assign_unique_choice_sets,
    choose_targets,
)
from tiny_omni_decision.audio_hard_negatives import make_transcript_record


def _record(sample_id, speaker, chapter, text):
    words = set(text.split())
    pronunciations = {word: tuple(word) for word in words}
    return make_transcript_record(sample_id, speaker, chapter, text, pronunciations)


def test_target_selection_is_deterministic_and_one_per_chapter():
    records = [
        _record("a-1-0.flac", "a", "1", "HELLO WORLD TODAY FRIEND"),
        _record("a-1-1.flac", "a", "1", "HELLO WORLD TOMORROW FRIEND"),
        _record("b-2-0.flac", "b", "2", "HELLO WORLD ALWAYS FRIEND"),
    ]
    targets_a = choose_targets(records, seed=17)
    targets_b = choose_targets(records, seed=17)
    assert [row.sample_id for row in targets_a] == [row.sample_id for row in targets_b]
    assert {row.chapter_id for row in targets_a} == {"1", "2"}


def test_hard_choice_sets_have_unique_non_target_donors():
    target = _record("1-10-0.flac", "1", "10", "HELLO WORLD TODAY FRIEND")
    donors = [
        _record("2-20-0.flac", "2", "20", "HELLO WORLD TOMORROW FRIEND"),
        _record("3-30-0.flac", "3", "30", "HELLO WORLD ALWAYS FRIEND"),
        _record("4-40-0.flac", "4", "40", "HELLO WORLD TOGETHER FRIEND"),
    ]
    queries, counts = assign_unique_choice_sets([target], [target, *donors])

    assert counts["query_sets_with_three_unique_hard_distractors"] == 1
    query = queries[0]
    assert len(set(query["option_ids"])) == 4
    assert query["option_ids"][query["correct_index"]] == target.sample_id
    assert target.sample_id not in {row["sample_id"] for row in query["distractor_metrics"]}
