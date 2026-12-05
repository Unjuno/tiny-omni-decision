import json

import pytest

from scripts.audit_librispeech_option_length_shortcuts import audit


def _row(sample_id: str, options: list[str], target: str) -> dict[str, object]:
    return {"id": sample_id, "options": options, "target": target}


def _write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_audit_uses_tie_aware_expected_accuracy_and_pairs_inputs(tmp_path):
    random_path = tmp_path / "random.jsonl"
    hard_path = tmp_path / "hard.jsonl"
    options = ["A B C", "D E", "F G H", "I J K"]
    rows = [_row("one", options, "D E"), _row("two", options, "A B C")]
    _write_rows(random_path, rows)
    _write_rows(hard_path, rows)

    result = audit(random_path, hard_path)

    assert result["paired_conditions"]["same_ids"] is True
    assert result["paired_conditions"]["same_targets"] is True
    assert result["paired_conditions"]["same_option_order"] is True
    assert result["paired_conditions"]["same_target_positions"] is True
    words = result["conditions"]["hard_distractors"]["heuristics"]["words"]
    assert words["expected_accuracy"]["shortest"] == pytest.approx(0.5)
    assert words["expected_accuracy"]["longest"] == pytest.approx(1.0 / 6.0)


def test_audit_rejects_unpaired_target_or_duplicate_options(tmp_path):
    random_path = tmp_path / "random.jsonl"
    hard_path = tmp_path / "hard.jsonl"
    options = ["A B", "C D", "E F", "G H"]
    _write_rows(random_path, [_row("one", options, "A B")])
    _write_rows(hard_path, [_row("one", options, "C D")])
    with pytest.raises(ValueError, match="different targets"):
        audit(random_path, hard_path)

    _write_rows(random_path, [_row("one", ["A B", "A  B", "E F", "G H"], "A B")])
    with pytest.raises(ValueError, match="duplicate options"):
        audit(random_path, hard_path)
