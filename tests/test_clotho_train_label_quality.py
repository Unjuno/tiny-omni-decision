from scripts.pretrained_reuse.audit_clotho_train_label_quality import audit_rows


def test_audit_preserves_vote_disagreement_and_source_groups():
    rows = [
        {
            "file_name": "clip-a.wav",
            "uploader": "group-1",
            "question": " Is   there a bell? ",
            "votes": ["yes", "yes", "no"],
            "target": 1,
        },
        {
            "file_name": "clip-b.wav",
            "uploader": "group-2",
            "question": "is there a bell?",
            "votes": ["no", "no", "no"],
            "target": 0,
        },
        {
            "file_name": "clip-a.wav",
            "uploader": "group-1",
            "question": "Is there a dog?",
            "votes": ["no", "no", "yes"],
            "target": 0,
        },
    ]

    result = audit_rows(rows)

    assert result["rows"] == 3
    assert result["unique_audio_assets"] == 2
    assert result["unique_uploader_groups"] == 2
    assert result["disagreement_rows"] == 2
    assert result["disagreement_rate"] == 2 / 3
    assert result["three_vote_patterns"] == {"2_to_1_no": 1, "2_to_1_yes": 1, "unanimous_no": 1}
    assert result["normalized_question_templates"] == 2
    assert result["question_template_clip_frequency"]["two_or_more_clips"] == 1
    assert result["selection_or_filtering_performed"] is False


def test_audit_rejects_target_mismatch_and_invalid_vote_count():
    row = {
        "file_name": "clip-a.wav",
        "uploader": "group-1",
        "question": "Is a bell audible?",
        "votes": ["yes", "no", "no"],
        "target": 1,
    }
    try:
        audit_rows([row])
    except ValueError as error:
        assert "target" in str(error)
    else:
        raise AssertionError("mismatched stored majority target was accepted")

    row["votes"] = ["yes", "no"]
    row["target"] = 1
    try:
        audit_rows([row])
    except ValueError as error:
        assert "exactly three" in str(error)
    else:
        raise AssertionError("row without exactly three votes was accepted")
