import json

import pytest

from scripts.audit_nlvr_train_position_shortcut import audit_position_shortcut


def test_position_rule_is_fit_only_on_training_rows(tmp_path):
    train_path = tmp_path / "train.jsonl"
    audit_path = tmp_path / "audit.json"
    rows = [
        {"identifier": "1-0", "label": "true"},
        {"identifier": "1-1", "label": "true"},
        {"identifier": "2-2", "label": "false"},
        {"identifier": "2-3", "label": "false"},
        {"identifier": "3-0", "label": "false"},
        {"identifier": "3-1", "label": "false"},
        {"identifier": "4-2", "label": "true"},
        {"identifier": "4-3", "label": "true"},
    ]
    train_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assignment = {
        "1-0": "train",
        "1-1": "train",
        "2-2": "train",
        "2-3": "train",
        "3-0": "development",
        "3-1": "development",
        "4-2": "development",
        "4-3": "development",
    }
    audit_path.write_text(
        json.dumps(
            {
                "splits": {
                    "sample_assignment": assignment,
                    "sample_assignment_sha256": "fixture",
                }
            }
        ),
        encoding="utf-8",
    )

    result = audit_position_shortcut(train_path, audit_path)

    assert result["position_rule_fit"]["0"]["predict"] == "true"
    assert result["position_rule_fit"]["2"]["predict"] == "false"
    assert result["splits"]["train"]["train_fitted_position_rule_accuracy"] == 1.0
    assert result["splits"]["development"]["train_fitted_position_rule_accuracy"] == 0.0
    assert result["splits"]["development"]["label_prior_accuracy"] == 0.5


@pytest.mark.parametrize(
    ("record", "assignment", "message"),
    [
        ({"identifier": "1-8", "label": "true"}, {"1-8": "train"}, "outside 0..3"),
        ({"identifier": "1-0", "label": "yes"}, {"1-0": "train"}, "unsupported label"),
        ({"identifier": "1-0", "label": "true"}, {}, "missing from frozen split"),
    ],
)
def test_invalid_rows_fail_closed(tmp_path, record, assignment, message):
    train_path = tmp_path / "train.jsonl"
    audit_path = tmp_path / "audit.json"
    train_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    audit_path.write_text(
        json.dumps(
            {
                "splits": {
                    "sample_assignment": assignment,
                    "sample_assignment_sha256": "fixture",
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        audit_position_shortcut(train_path, audit_path)
