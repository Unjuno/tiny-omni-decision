import io

from scripts.audit_tallyqa_train_contrast import audit_rows, iter_array_items


def _row(question: str, image: str, answer: int) -> dict:
    return {
        "normalized_question": question,
        "media_sha256": image,
        "answer": answer,
        "options": [{"value": value} for value in range(16)],
    }


def test_train_array_reader_stops_before_invalid_validation_payload() -> None:
    source = io.StringIO('{"train": [{"id": 1}], "validation": [not-json')
    assert list(iter_array_items(source)) == [{"id": 1}]


def test_audit_counts_cross_image_answer_contrasts() -> None:
    result = audit_rows([
        _row("how many objects", "image-a", 2),
        _row("how many objects", "image-b", 3),
        _row("how many objects", "image-c", 3),
        _row("different question", "image-a", 1),
    ])
    assert result["questions_with_multiple_answers_across_images"] == 1
    assert result["within_question_maximum_disjoint_pair_count"] == 1
    assert result["greedy_globally_image_disjoint_pairs"] == 1
    assert result["malformed_16_choice_rows"] == 0


def test_audit_excludes_contradictory_question_image_groups() -> None:
    result = audit_rows([
        _row("how many objects", "image-a", 2),
        _row("how many objects", "image-a", 3),
        _row("how many objects", "image-b", 4),
    ])
    assert result["contradictory_question_image_groups"] == 1
    assert result["questions_with_multiple_answers_across_images"] == 0


def test_disjoint_pair_count_handles_three_answer_classes() -> None:
    rows = [
        _row("count this", f"image-{label}-{index}", label)
        for label, count in ((0, 3), (1, 3), (2, 3))
        for index in range(count)
    ]
    result = audit_rows(rows)
    assert result["within_question_maximum_disjoint_pair_count"] == 4
    assert result["greedy_globally_image_disjoint_pairs"] == 4
