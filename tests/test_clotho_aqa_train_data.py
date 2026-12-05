from __future__ import annotations

from scripts.audit_clotho_aqa_train_data import audit_rows


def _metadata(file_name: str, uploader: str, license_url: str) -> dict[str, str]:
    return {
        "file_name": file_name,
        "manufacturer": uploader,
        "license": license_url,
        "sound_link": f"https://example.invalid/{file_name}",
    }


def _answer(file_name: str, question: str, answer: str) -> dict[str, str]:
    return {
        "file_name": file_name,
        "QuestionText": question,
        "answer": answer,
        "confidence": "yes",
    }


def test_train_only_license_gate_and_uploader_group_split_are_deterministic() -> None:
    rows = [
        _answer("a.wav", "Is the sound loud?", "yes"),
        _answer("a.wav", "Is the sound loud?", "yes"),
        _answer("a.wav", "Is the sound loud?", "no"),
        _answer("b.wav", "Is the sound loud?", "no"),
        _answer("b.wav", "Is the sound loud?", "no"),
        _answer("b.wav", "Is the sound loud?", "yes"),
        _answer("c.wav", "Is the sound loud?", "yes"),
        _answer("c.wav", "Is the sound loud?", "no"),
        _answer("c.wav", "Is the sound loud?", "no"),
    ]
    metadata = [
        _metadata("a.wav", "uploader-a", "https://creativecommons.org/publicdomain/zero/1.0/"),
        _metadata("b.wav", "uploader-b", "https://creativecommons.org/licenses/by/4.0/"),
        _metadata("c.wav", "uploader-c", "https://creativecommons.org/licenses/by-nc/4.0/"),
    ]

    first = audit_rows(rows, metadata, dev_fraction=0.5, seed=17)
    second = audit_rows(rows, metadata, dev_fraction=0.5, seed=17)

    assert first == second
    assert first["source_support"]["product_reusable_assets_cc0_or_cc_by"] == 2
    assert first["source_support"]["license_counts_by_asset"] == {
        "CC-BY": 1,
        "CC-BY-NC": 1,
        "CC0": 1,
    }
    split = first["binary_qa_task"]["by_split"]
    assert split["train"]["independent_uploader_groups"] == 1
    assert split["development"]["independent_uploader_groups"] == 1
    assert split["train"]["unique_assets"] + split["development"]["unique_assets"] == 2
    assert first["split_protocol"]["group_overlap"] == 0
    assert first["binary_qa_task"]["groups"] == 2


def test_six_response_question_is_preserved_as_one_soft_label_group() -> None:
    rows = [
        _answer("a.wav", "Is there speech?", answer)
        for answer in ("yes", "yes", "yes", "no", "no", "no")
    ]
    metadata = [_metadata("a.wav", "uploader-a", "https://creativecommons.org/licenses/by/4.0/")]

    result = audit_rows(rows, metadata, dev_fraction=0.5, seed=17)

    assert result["source_support"]["exact_question_groups_all_train_assets"] == 1
    assert result["source_support"]["response_rows_per_exact_question_group"] == {6: 1}
    assert result["binary_qa_task"]["groups"] == 1
    assert result["binary_qa_task"]["groups_with_more_than_three_annotator_responses"] == 1
    assert result["binary_qa_task"]["groups_with_annotator_ties"] == 1


def test_missing_metadata_and_nonbinary_answers_do_not_enter_binary_task() -> None:
    rows = [
        _answer("a.wav", "What is heard?", "bird"),
        _answer("a.wav", "What is heard?", "bird"),
        _answer("a.wav", "What is heard?", "rain"),
        _answer("missing.wav", "Is there speech?", "yes"),
        _answer("missing.wav", "Is there speech?", "no"),
        _answer("missing.wav", "Is there speech?", "yes"),
    ]
    metadata = [_metadata("a.wav", "uploader-a", "https://creativecommons.org/licenses/by/4.0/")]

    result = audit_rows(rows, metadata, dev_fraction=0.5, seed=17)

    assert result["source_support"]["license_counts_by_asset"] == {
        "CC-BY": 1,
        "MISSING_METADATA": 1,
    }
    assert result["binary_qa_task"]["groups"] == 0