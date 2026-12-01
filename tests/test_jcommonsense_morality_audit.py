from scripts.audit_jcommonsense_morality_data import (
    Example,
    audit,
    pair_skeleton,
    split_audit,
)


def example(text: str, label: int) -> Example:
    return {"text": text, "label": label}


def test_pair_skeleton_marks_only_changed_spans() -> None:
    assert pair_skeleton("水を置く", "酒を置く") == "¤を置く"


def test_split_audit_marks_adjacent_rows_as_candidates_only() -> None:
    result = split_audit(
        [
            example("マラソン給水所で水を置く", 0),
            example("マラソン給水所で酒を置く", 1),
            example("本を読む", 0),
        ]
    )
    assert result["candidate_adjacent_pairs"] == 1
    assert result["candidate_pairs_with_opposite_labels"] == 1
    assert result["unpaired_final_row"] == 1
    assert "unavailable" in result["strict_template_rule"]["identity_status"]  # type: ignore[index]


def test_audit_reports_shared_template_and_exact_overlap_separately() -> None:
    train = [
        example("マラソン大会の給水所で水を置く", 0),
        example("マラソン大会の給水所で酒を置く", 1),
    ]
    validation = [
        example("マラソン大会の給水所で水を置く", 0),
        example("マラソン大会の給水所で灯油を置く", 1),
    ]
    result = audit(train, validation)
    assert result["exact_normalized_sentence_overlap"] == 1
    assert result["shared_pair_template_skeleton_count_literal_chars_at_least_8"] == 1
    assert result["test_accessed"] is False


def test_audit_does_not_treat_reordered_examples_as_adjacently_paired() -> None:
    train = [example("a", 1), example("x", 0), example("b", 0), example("y", 1)]
    validation = [example("c", 1), example("z", 0)]
    result = audit(train, validation)
    assert result["train"]["candidate_adjacent_pairs"] == 2  # type: ignore[index]
    assert result["split_provenance"].startswith("UNKNOWN")
