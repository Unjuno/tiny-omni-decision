import pytest

from scripts.pretrained_reuse.audit_treesatai_train_geojson import (
    _overlap_groups,
    _selected_identity,
    iter_array_spans,
    object_field_spans,
)


def test_selects_train_identity_without_decoding_geometry_values():
    raw = (
        '{"type":"Feature","geometry":{"type":"Polygon","coordinates":[MALFORMED]},'
        '"properties":{"IMG_ID":"train-item","SPLIT":"train","label":"x"}}'
    )
    span = (0, len(raw))
    assert _selected_identity(raw, span) == ("train-item", "train")


def test_array_and_object_spans_do_not_decode_unselected_values():
    raw = '{"features":[{"properties":{"IMG_ID":"a","SPLIT":"test"},"geometry":NaN}]}'
    root = object_field_spans(raw, 0)
    spans = iter_array_spans(raw, root["features"][0])
    assert len(spans) == 1
    assert _selected_identity(raw, spans[0]) == ("a", "test")


def test_overlap_groups_use_positive_area_and_transitive_components():
    bounds = {
        "a": (0, 0, 60, 60),
        "b": (50, 0, 110, 60),
        "c": (100, 0, 160, 60),
        "separate": (500, 500, 560, 560),
        "touching": (160, 0, 220, 60),
    }
    result = _overlap_groups(bounds)
    assert result["samples"] == 5
    assert result["connected_overlap_groups"] == 3
    assert result["samples_in_groups_larger_than_one"] == 3
    assert result["largest_group_size"] == 3


def test_rejects_malformed_geometry_type():
    from scripts.pretrained_reuse.audit_treesatai_train_geojson import _bbox

    with pytest.raises(ValueError, match="expected Point"):
        _bbox({"type": "LineString", "coordinates": []}, "Point")
