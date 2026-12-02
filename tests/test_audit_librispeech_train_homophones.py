from scripts.pretrained_reuse.audit_librispeech_train_homophones import (
    _build_nfa,
    audit_rows,
    languages_intersect,
    parse_pronunciations,
)


def test_alternate_pronunciations_are_retained_and_detected() -> None:
    pronunciations = parse_pronunciations(
        "WORD W ER1 D\nWORD(1) W AO1 R D\nSAME S EY1 M\n"
    )
    assert len(pronunciations["WORD"]) == 2
    target = _build_nfa("WORD", pronunciations)
    candidate = _build_nfa("SAME", {**pronunciations, "SAME": {("W", "AO", "R", "D")}})
    assert target is not None and candidate is not None
    assert languages_intersect(target, candidate)


def test_audit_excludes_the_correct_option_from_homophone_counts() -> None:
    pronunciations = parse_pronunciations("CAT K AE1 T\nBAT B AE1 T\n")
    rows = [
        {
            "sample_id": "s1",
            "speaker_id": "speaker1",
            "target_index": 0,
            "target_text": "CAT",
            "options_by_condition": {
                "random_distractors": ["CAT", "BAT", "BAT", "BAT"],
                "hard_distractors": ["CAT", "BAT", "BAT", "BAT"],
            },
        }
    ]
    result = audit_rows(rows, pronunciations)
    assert result["random_distractors"]["rows_with_homophone_distractor"] == 0
    assert result["hard_distractors"]["homophone_distractor_pairs"] == 0


def test_identical_pronunciation_option_is_counted_once_as_pair() -> None:
    pronunciations = parse_pronunciations("RIGHT R AY1 T\nWRITE R AY1 T\n")
    rows = [
        {
            "sample_id": "s1",
            "speaker_id": "speaker1",
            "target_index": 0,
            "target_text": "RIGHT",
            "options_by_condition": {
                "random_distractors": ["RIGHT", "WRITE", "WRITE", "WRITE"],
                "hard_distractors": ["RIGHT", "WRITE", "WRITE", "WRITE"],
            },
        }
    ]
    result = audit_rows(rows, pronunciations)
    assert result["hard_distractors"]["homophone_distractor_pairs"] == 3
    assert result["hard_distractors"]["rows_with_homophone_distractor"] == 1
