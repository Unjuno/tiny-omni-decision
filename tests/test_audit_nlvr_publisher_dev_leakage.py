from __future__ import annotations

import pytest

from scripts.audit_nlvr_publisher_dev_leakage import (
    _png_blob_ids,
    canonical_representation,
    post_quarantine_component_support,
    train_fitted_position_accuracy,
)


def test_canonical_representation_ignores_box_order() -> None:
    left = [[{"color": "yellow", "x_loc": 1}], [{"color": "black", "x_loc": 2}]]
    right = list(reversed(left))

    assert canonical_representation(left) == canonical_representation(right)


def test_position_rule_is_fit_on_train_only_and_scored_on_dev() -> None:
    train = [
        {"identifier": "1-0", "label": "true"},
        {"identifier": "2-0", "label": "true"},
        {"identifier": "3-0", "label": "false"},
        {"identifier": "4-1", "label": "false"},
    ]
    dev = [
        {"identifier": "5-0", "label": "true"},
        {"identifier": "6-0", "label": "false"},
        {"identifier": "7-1", "label": "true"},
    ]

    result = train_fitted_position_accuracy(train, dev)

    assert result["position_to_label"] == {"0": "true", "1": "false"}
    assert result["correct_dev_rows"] == 1
    assert result["accuracy"] == pytest.approx(1 / 3)


def test_image_overlap_uses_blob_identity_and_fails_closed_on_truncation() -> None:
    tree = {
        "truncated": False,
        "tree": [
            {"path": "a.png", "type": "blob", "sha": "same"},
            {"path": "metadata.json", "type": "blob", "sha": "ignored"},
        ],
    }
    assert _png_blob_ids(tree) == {"same"}
    with pytest.raises(ValueError, match="truncated"):
        _png_blob_ids({"truncated": True, "tree": []})


def test_post_quarantine_support_groups_parent_and_image_permutations() -> None:
    representation = [[{"color": "yellow", "x_loc": 1}]]
    rows = [
        {
            "identifier": "10-0",
            "directory": "a",
            "sentence": "Same input",
            "structured_rep": representation,
            "label": "true",
        },
        {
            "identifier": "10-1",
            "directory": "a",
            "sentence": "Same input",
            "structured_rep": representation,
            "label": "false",
        },
        {
            "identifier": "20-0",
            "directory": "b",
            "sentence": "Other input",
            "structured_rep": [[{"color": "black", "x_loc": 2}]],
            "label": "true",
        },
    ]
    tree = {
        "tree": [
            {
                "path": f"images/{row['directory']}/train-{row['identifier']}-{permutation}.png",
                "type": "blob",
                "sha": "shared" if index < 2 else f"unique-{permutation}",
            }
            for index, row in enumerate(rows)
            for permutation in range(6)
        ]
    }

    result = post_quarantine_component_support(rows, tree, set())

    assert result["rows_after_quarantine"] == 3
    assert result["independent_components"] == 2
    assert result["presentation_position_label_component_support"]["0"]["true"] == 2
    assert result["presentation_position_label_component_support"]["1"]["false"] == 1
