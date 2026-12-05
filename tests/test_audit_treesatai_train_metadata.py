from __future__ import annotations

import json

import pytest

from scripts.pretrained_reuse import audit_treesatai_train_metadata as audit


def _feature(split: str, label: str) -> bytes:
    value = {
        "type": "Feature",
        "properties": {
            "SPLIT": split,
            "ID": "17",
            "SOURCE": "BI_NLF",
            "YEAR": "2018",
            "SECRET_LABEL": label,
        },
        "geometry": {"type": "Point", "coordinates": [500000.0, 5700000.0]},
    }
    return json.dumps(value).encode("utf-8")


def test_geojson_feature_iterator_only_decodes_train_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train = _feature("train", "TRAIN_ONLY")
    test = _feature("test", "HELD_OUT_LABEL_MUST_NOT_BE_DECODED")
    payload = b'{"type":"FeatureCollection","features":[' + test + b"," + train + b"]}"

    chunks = list(audit.iter_geojson_feature_chunks(payload))
    assert len(chunks) == 2
    assert not audit.is_train_feature_chunk(chunks[0])
    assert audit.is_train_feature_chunk(chunks[1])

    original_loads = audit.json.loads
    decoded: list[bytes] = []

    def capture_train_only(data: bytes) -> dict:
        decoded.append(data)
        return original_loads(data)

    monkeypatch.setattr(audit.json, "loads", capture_train_only)
    assert audit._feature_safe_fields(chunks[0]) is None
    selected = audit._feature_safe_fields(chunks[1])
    assert selected is not None
    assert len(decoded) == 1
    assert b"HELD_OUT_LABEL_MUST_NOT_BE_DECODED" not in decoded[0]
    assert selected["sample_id"] == "17"
    assert selected["source"] == "BI_NLF"


def test_train_filename_labels_and_source_are_parsed_without_test_list() -> None:
    parsed = audit.parse_train_filename("Fagus_sylvatica_6_154201_BI_NLF.tif")
    assert parsed == {
        "sample_id": "154201",
        "source": "BI",
        "species": "Fagus_sylvatica",
        "age": 6,
    }


def test_spatial_assignment_and_bounds_are_deterministic() -> None:
    assert audit._block(500_000.0, 5_700_000.0) == audit._block(500_000.0, 5_700_000.0)
    block = audit._block(500_000.0, 5_700_000.0)
    assert audit._fold_for_block(*block) == audit._fold_for_block(*block)
    bounds = audit._bounds(
        {
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [60.8, 0.0], [60.8, 60.8], [0.0, 60.8], [0.0, 0.0]]],
        }
    )
    assert bounds == (0.0, 0.0, 60.8, 60.8)


def test_geojson_crs_is_read_from_header_before_feature_array() -> None:
    payload = (
        b'{"type":"FeatureCollection","crs":{"type":"name",'
        b'"properties":{"name":"urn:ogc:def:crs:EPSG::25832"}},'
        b'"features":[]}'
    )
    assert audit._crs_from_header(payload) == audit.EXPECTED_CRS


def test_filename_parser_rejects_unexpected_source() -> None:
    with pytest.raises(ValueError, match="unexpected TreeSatAI TRAIN filename"):
        audit.parse_train_filename("Fagus_sylvatica_6_154201_UNKNOWN_NLF.tif")
