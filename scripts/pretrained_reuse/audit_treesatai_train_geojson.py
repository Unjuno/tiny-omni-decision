"""Join TreeSatAI TRAIN IDs to train-only GeoJSON geometries."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_treesatai_train_file_list import (
    TRAIN_LIST_MD5,
    TRAIN_LIST_SHA256,
)
from scripts.pretrained_reuse.audit_treesatai_train_label_json import (
    _skip_value,
)

GEOJSON_MD5 = "aa749718f3cb76c1dfc9cddc2ed201db"
GEOJSON_SHA256 = "c73d6143a2e635fb673924aea7015260c8ee00c5864da7a5a6702392f5c5d4d9"
MEMBERS = {
    "geojson/p.GeoJSON": "Point",
    "geojson/bb_60m.GeoJSON": "Polygon",
    "geojson/bb_200m.GeoJSON": "Polygon",
}


def object_field_spans(text: str, start: int, end: int | None = None) -> dict[str, tuple[int, int]]:
    """Return value spans for an object, skipping values without decoding them."""
    if end is None:
        end = len(text)
    index = start
    while index < end and text[index].isspace():
        index += 1
    if index >= end or text[index] != "{":
        raise ValueError("expected JSON object")
    index += 1
    decoder = json.JSONDecoder()
    spans: dict[str, tuple[int, int]] = {}
    while True:
        while index < end and (text[index].isspace() or text[index] == ","):
            index += 1
        if index >= end:
            raise ValueError("unterminated JSON object")
        if text[index] == "}":
            return spans
        key, next_index = decoder.raw_decode(text, index)
        if not isinstance(key, str) or key in spans:
            raise ValueError("invalid or duplicate JSON object key")
        index = next_index
        while index < end and text[index].isspace():
            index += 1
        if index >= end or text[index] != ":":
            raise ValueError("expected colon after JSON object key")
        index += 1
        while index < end and text[index].isspace():
            index += 1
        value_start = index
        value_end = _skip_value(text, index)
        if value_end > end:
            raise ValueError("object value extends beyond object boundary")
        spans[key] = (value_start, value_end)
        index = value_end


def iter_array_spans(text: str, start: int) -> list[tuple[int, int]]:
    """Return spans of array values, without decoding the values."""
    index = start
    while index < len(text) and text[index].isspace():
        index += 1
    if index == len(text) or text[index] != "[":
        raise ValueError("expected JSON array")
    index += 1
    spans: list[tuple[int, int]] = []
    while True:
        while index < len(text) and (text[index].isspace() or text[index] == ","):
            index += 1
        if index == len(text):
            raise ValueError("unterminated JSON array")
        if text[index] == "]":
            return spans
        value_start = index
        value_end = _skip_value(text, index)
        spans.append((value_start, value_end))
        index = value_end


def _decode_span(text: str, span: tuple[int, int]) -> Any:
    value, end = json.JSONDecoder().raw_decode(text, span[0])
    if end != span[1]:
        raise ValueError("JSON decoder did not consume the selected value span")
    return value


def _selected_identity(text: str, span: tuple[int, int]) -> tuple[str, str]:
    fields = object_field_spans(text, *span)
    if "properties" not in fields:
        raise ValueError("GeoJSON feature has no properties object")
    props = object_field_spans(text, *fields["properties"])
    if "IMG_ID" not in props or "SPLIT" not in props:
        raise ValueError("GeoJSON properties lack IMG_ID or SPLIT")
    image_id = _decode_span(text, props["IMG_ID"])
    split = _decode_span(text, props["SPLIT"])
    if not isinstance(image_id, str) or not isinstance(split, str):
        raise ValueError("GeoJSON IMG_ID and SPLIT must be strings")
    return image_id, split


def _bbox(geometry: dict[str, Any], expected_type: str) -> tuple[float, float, float, float]:
    if geometry.get("type") != expected_type:
        raise ValueError(f"expected {expected_type} geometry")
    coords = geometry.get("coordinates")
    if expected_type == "Point":
        points = [coords]
    else:
        points = [point for ring in coords for point in ring]
    if not points or any(len(point) < 2 for point in points):
        raise ValueError("empty or malformed geometry coordinates")
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    if not all(math.isfinite(v) for v in xs + ys):
        raise ValueError("non-finite geometry coordinate")
    return min(xs), min(ys), max(xs), max(ys)


def _overlap_groups(bounds_by_id: dict[str, tuple[float, float, float, float]]) -> dict[str, Any]:
    """Connected components of positive-area axis-aligned patch overlaps."""
    parent = {key: key for key in bounds_by_id}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(left: str, right: str) -> None:
        lroot, rroot = find(left), find(right)
        if lroot != rroot:
            parent[rroot] = lroot

    cells: dict[tuple[int, int], list[str]] = defaultdict(list)
    cell_size = max(
        max(bounds[2] - bounds[0], bounds[3] - bounds[1]) for bounds in bounds_by_id.values()
    )
    if cell_size <= 0:
        raise ValueError("patch boxes must have positive area")
    for key, (min_x, min_y, max_x, max_y) in bounds_by_id.items():
        xmin, xmax = math.floor(min_x / cell_size), math.floor(max_x / cell_size)
        ymin, ymax = math.floor(min_y / cell_size), math.floor(max_y / cell_size)
        candidates: set[str] = set()
        for xcell in range(xmin, xmax + 1):
            for ycell in range(ymin, ymax + 1):
                candidates.update(cells[(xcell, ycell)])
        for other in candidates:
            omin_x, omin_y, omax_x, omax_y = bounds_by_id[other]
            if min(max_x, omax_x) > max(min_x, omin_x) and min(max_y, omax_y) > max(min_y, omin_y):
                union(key, other)
        for xcell in range(xmin, xmax + 1):
            for ycell in range(ymin, ymax + 1):
                cells[(xcell, ycell)].append(key)

    groups = Counter(find(key) for key in bounds_by_id)
    sizes = Counter(groups.values())
    return {
        "samples": len(bounds_by_id),
        "connected_overlap_groups": len(groups),
        "samples_in_groups_larger_than_one": sum(
            size * count for size, count in sizes.items() if size > 1
        ),
        "largest_group_size": max(groups.values(), default=0),
        "group_size_histogram": {str(size): count for size, count in sorted(sizes.items())},
    }


def audit(train_list_path: Path, geojson_zip_path: Path) -> dict[str, Any]:
    train_bytes = train_list_path.read_bytes()
    if (
        hashlib.md5(train_bytes, usedforsecurity=False).hexdigest() != TRAIN_LIST_MD5
        or hashlib.sha256(train_bytes).hexdigest() != TRAIN_LIST_SHA256
    ):
        raise ValueError("TRAIN filename list hash mismatch")
    train_lines = train_bytes.decode("utf-8").splitlines()
    train_names = {line.strip() for line in train_lines if line.strip()}
    if len(train_names) != len(train_lines):
        raise ValueError("TRAIN filename list contains duplicates or blank rows")
    stems = {name.removesuffix(".tif"): name for name in train_names}
    archive_bytes = geojson_zip_path.read_bytes()
    if (
        hashlib.md5(archive_bytes, usedforsecurity=False).hexdigest() != GEOJSON_MD5
        or hashlib.sha256(archive_bytes).hexdigest() != GEOJSON_SHA256
    ):
        raise ValueError("GeoJSON archive hash mismatch")

    results: dict[str, Any] = {}
    train_bounds: dict[str, dict[str, tuple[float, float, float, float]]] = defaultdict(dict)
    for member, expected_geom in MEMBERS.items():
        with zipfile.ZipFile(geojson_zip_path) as archive:
            expected_members = [
                "geojson/",
                "geojson/bb_200m.GeoJSON",
                "geojson/bb_60m.GeoJSON",
                "geojson/p.GeoJSON",
            ]
            if archive.namelist() != expected_members:
                raise ValueError("GeoJSON archive member list differs from pinned record")
            text = archive.read(member).decode("utf-8")
        root_fields = object_field_spans(text, 0)
        if "features" not in root_fields:
            raise ValueError("GeoJSON has no features array")
        feature_spans = iter_array_spans(text, root_fields["features"][0])
        crs = _decode_span(text, root_fields["crs"]) if "crs" in root_fields else None
        selected: dict[str, tuple[float, float, float, float]] = {}
        seen_train: set[str] = set()
        train_property_keys: Counter[str] = Counter()
        patch_widths: list[float] = []
        patch_heights: list[float] = []
        extent_histogram: Counter[str] = Counter()
        train_split_count = 0
        non_train_skipped = 0
        for feature_span in feature_spans:
            image_id, split = _selected_identity(text, feature_span)
            if split != "train":
                non_train_skipped += 1
                continue
            train_split_count += 1
            if image_id not in stems:
                raise ValueError(f"GeoJSON declares non-whitelisted image as train: {image_id}")
            if image_id in seen_train:
                raise ValueError(f"duplicate TRAIN GeoJSON IMG_ID: {image_id}")
            seen_train.add(image_id)
            feature = _decode_span(text, feature_span)
            train_property_keys.update(feature["properties"].keys())
            bounds = _bbox(feature["geometry"], expected_geom)
            selected[stems[image_id]] = bounds
            if member != "geojson/p.GeoJSON":
                width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
                expected_size = 60.0 if "60m" in member else 200.0
                if abs(width - expected_size) > 2.0 or abs(height - expected_size) > 2.0:
                    raise ValueError(
                        f"unexpected TRAIN patch extent for {stems[image_id]}: {width}x{height}"
                    )
                patch_widths.append(width)
                patch_heights.append(height)
                extent_histogram[f"{width:.2f}x{height:.2f}"] += 1
        missing = train_names - selected.keys()
        if missing:
            raise ValueError(f"{len(missing)} TRAIN names missing from {member}")
        results[member] = {
            "feature_count": len(feature_spans),
            "train_split_features": train_split_count,
            "train_filename_matches": len(selected),
            "non_train_geometries_skipped_without_decoding": non_train_skipped,
            "geometry_type": expected_geom,
            "crs": crs,
            "train_property_key_counts": dict(sorted(train_property_keys.items())),
            "patch_width_range": [min(patch_widths), max(patch_widths)] if patch_widths else None,
            "patch_height_range": (
                [min(patch_heights), max(patch_heights)] if patch_heights else None
            ),
            "patch_extent_histogram": dict(sorted(extent_histogram.items())),
        }
        if member != "geojson/p.GeoJSON":
            train_bounds[member] = selected

    results["spatial_patch_overlap_groups"] = {
        member: _overlap_groups(bounds) for member, bounds in train_bounds.items()
    }
    return {
        "schema_version": 1,
        "source_revision": "zenodo:6780578@1.0.1",
        "scope": {
            "train_filename_list_hash_verified": True,
            "geojson_archive_hash_verified": True,
            "only_declared_train_geometries_decoded": True,
            "non_train_geometry_values_decoded": False,
            "publisher_test_filename_list_opened": False,
            "publisher_test_metrics_computed": False,
            "sealed_audit_opened": False,
            "training_or_inference_run": False,
        },
        "train_samples": len(train_names),
        "members": results,
        "parent_stand_group": "UNKNOWN_NOT_PRESENT_IN_INSPECTED_TRAIN_FEATURE_PROPERTIES",
        "spatial_groups_are_patch_overlap_components_not_parent_stand_ids": True,
        "admitted_for_model_fit": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--geojson-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.output}")
    result = audit(args.train_list, args.geojson_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
