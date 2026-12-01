import pytest

from scripts.audit_jcommonsense_group_label_quality import audit_group_label_quality
from scripts.audit_jcommonsense_morality_data import Example


def ex(text: str, label: int) -> Example:
    return {"text": text, "label": label}


def test_exact_text_conflicting_labels_are_counted_without_relabeling() -> None:
    result = audit_group_label_quality(
        [ex("same sentence", 0), ex("same sentence", 1), ex("other", 0)],
        [0, 0, 1],
    )
    assert result["exact_text_label_conflict_keys"] == 1
    assert result["conflict_row_indices_and_labels"] == [{"rows": [0, 1], "labels": [0, 1]}]
    assert result["rows_in_mixed_label_groups"] == 2


def test_distinct_contrast_rows_in_one_group_are_not_called_label_conflicts() -> None:
    result = audit_group_label_quality(
        [ex("the action is allowed", 0), ex("the action is wrong", 1)], [7, 7]
    )
    assert result["exact_text_label_conflict_keys"] == 0
    assert result["mixed_label_group_count"] == 1
    assert "not an annotation-error estimate" in result["mixed_group_interpretation"]


def test_group_label_audit_requires_one_group_id_per_row() -> None:
    with pytest.raises(ValueError, match="one group ID"):
        audit_group_label_quality([ex("only row", 0)], [])
