import json

import pytest

from scripts.pretrained_reuse.audit_treesatai_train_label_json import extract_train_labels


def test_extracts_only_whitelisted_train_values_and_skips_other_value_contents():
    raw = '{"train.tif":[["Pinus",1.0]],"test.tif":{"secret":[1,2,{"x":"y"}]}}'
    selected, skipped = extract_train_labels(raw, {"train.tif"})
    assert selected == {"train.tif": [["Pinus", 1.0]]}
    assert skipped == 1


def test_handles_escaped_strings_and_nested_non_train_values():
    raw = json.dumps(
        {
            "train.tif": [["Pinus", 1.0]],
            "other.tif": {"text": 'escaped " quote', "values": [True, None, 3]},
        }
    )
    selected, skipped = extract_train_labels(raw, {"train.tif"})
    assert selected == {"train.tif": [["Pinus", 1.0]]}
    assert skipped == 1


def test_rejects_duplicate_keys_and_trailing_data():
    with pytest.raises(ValueError, match="duplicate label key"):
        extract_train_labels('{"train.tif":[],"train.tif":[]}', {"train.tif"})
    with pytest.raises(ValueError, match="trailing"):
        extract_train_labels('{"train.tif":[]} garbage', {"train.tif"})


def test_selected_value_is_valid_json():
    raw = '{"train.tif":[["Fagus",0.7],["Pinus",0.3]],"other.tif":[["X",NaN]]}'
    selected, skipped = extract_train_labels(raw, {"train.tif"})
    assert selected == json.loads('{"train.tif":[["Fagus",0.7],["Pinus",0.3]]}')
    assert skipped == 1


def test_preserves_out_of_range_source_values_without_normalizing():
    selected, skipped = extract_train_labels(
        '{"train.tif":[["Fagus",1.77931]],"other.tif":[]}', {"train.tif"}
    )
    assert selected["train.tif"] == [["Fagus", 1.77931]]
    assert skipped == 1
