"""Audit the pinned TreeSatAI TRAIN index and TRAIN-only geometry metadata.

This reader deliberately decodes feature properties only after the raw
GeoJSON feature declares ``SPLIT == train``. It does not read labels.zip,
test_filenames.lst, image payloads, or test feature properties.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

RECORD_URL = "https://zenodo.org/records/6780578"
RECORD_VERSION = "1.0.1"
TRAIN_LIST = "train_filenames.lst"
GEOJSON_ZIP = "geojson.zip"
EXPECTED_FILES = {
    TRAIN_LIST: {"bytes": 1_661_374, "md5": "a1a0148e8120b0268f76d2e98a68436f"},
    GEOJSON_ZIP: {"bytes": 8_067_442, "md5": "aa749718f3cb76c1dfc9cddc2ed201db"},
}
GEOJSON_ENTRIES = {
    "geojson/p.GeoJSON": {"bytes": 22_395_683, "extent_m": None},
    "geojson/bb_60m.GeoJSON": {"bytes": 33_525_425, "extent_m": 60.8},
    "geojson/bb_200m.GeoJSON": {"bytes": 33_524_689, "extent_m": 200.0},
}
SPATIAL_BLOCK_METERS = 5_000
FOLD_COUNT = 5
FOOTPRINT_GUARD_METERS = 200
EXPECTED_CRS = "urn:ogc:def:crs:EPSG::25832"


def _hash_file(path: Path) -> dict[str, Any]:
    digest_md5 = hashlib.md5(usedforsecurity=False)
    digest_sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            size += len(chunk)
            digest_md5.update(chunk)
            digest_sha256.update(chunk)
    return {"bytes": size, "md5": digest_md5.hexdigest(), "sha256": digest_sha256.hexdigest()}


def parse_train_filename(filename: str) -> dict[str, Any]:
    """Parse labels and source only from the publisher's TRAIN filename list."""
    match = re.fullmatch(
        r"(?P<prefix>.+)_(?P<sample_id>\d+)_(?P<source>BI|WEFL)_NLF\.tif", filename
    )
    if match is None:
        raise ValueError(f"unexpected TreeSatAI TRAIN filename: {filename!r}")
    parts = match.group("prefix").split("_")
    if len(parts) < 2:
        raise ValueError(f"species name is incomplete in {filename!r}")
    age_token = parts.pop()
    if not age_token.isdigit():
        raise ValueError(f"age class is not numeric in {filename!r}")
    return {
        "sample_id": match.group("sample_id"),
        "source": match.group("source"),
        "species": "_".join(parts),
        "age": int(age_token),
    }


def iter_geojson_feature_chunks(payload: bytes) -> Iterator[bytes]:
    """Yield raw Feature objects without decoding their property values."""
    marker = payload.find(b'"features"')
    if marker < 0:
        raise ValueError("GeoJSON has no features array")
    index = payload.find(b"[", marker)
    if index < 0:
        raise ValueError("GeoJSON features value is not an array")
    index += 1
    while index < len(payload):
        while index < len(payload) and payload[index] in b" \r\n\t,":
            index += 1
        if index >= len(payload) or payload[index] == ord("]"):
            return
        if payload[index] != ord("{"):
            raise ValueError(f"expected a feature object at byte {index}")
        start = index
        depth = 0
        quoted = False
        escaped = False
        while index < len(payload):
            byte = payload[index]
            if quoted:
                if escaped:
                    escaped = False
                elif byte == ord("\\"):
                    escaped = True
                elif byte == ord('"'):
                    quoted = False
            elif byte == ord('"'):
                quoted = True
            elif byte == ord("{"):
                depth += 1
            elif byte == ord("}"):
                depth -= 1
                if depth == 0:
                    index += 1
                    yield payload[start:index]
                    break
            index += 1
        else:
            raise ValueError("unterminated GeoJSON feature object")


def is_train_feature_chunk(chunk: bytes) -> bool:
    """Read only the split marker; do not decode properties for other splits."""
    match = re.search(rb'"SPLIT"\s*:\s*"([^"]+)"', chunk)
    return match is not None and match.group(1) == b"train"


def _crs_from_header(payload: bytes) -> str:
    marker = payload.find(b'"features"')
    if marker < 0:
        raise ValueError("GeoJSON has no features array")
    header = payload[:marker]
    match = re.search(rb'"crs"\s*:\s*\{.*?"name"\s*:\s*"([^"]+)"', header, re.DOTALL)
    if match is None:
        raise ValueError("GeoJSON coordinate reference is not declared")
    return match.group(1).decode("ascii")


def _feature_safe_fields(chunk: bytes) -> dict[str, Any] | None:
    if not is_train_feature_chunk(chunk):
        return None
    feature = json.loads(chunk)
    properties = feature["properties"]
    # Do not read IMG_ID, AKL, BT_*, or l* label values from the GeoJSON.
    return {
        "sample_id": str(properties["ID"]),
        "source": str(properties["SOURCE"]),
        "split": str(properties["SPLIT"]),
        "year": str(properties["YEAR"]),
        "geometry": feature["geometry"],
    }


def _bounds(geometry: dict[str, Any]) -> tuple[float, float, float, float]:
    if geometry["type"] == "Point":
        x, y = geometry["coordinates"]
        return float(x), float(y), float(x), float(y)
    if geometry["type"] != "Polygon":
        raise ValueError(f"unexpected geometry type: {geometry['type']!r}")
    points = [point for ring in geometry["coordinates"] for point in ring]
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _fold_for_block(block_x: int, block_y: int) -> int:
    token = f"{block_x},{block_y}".encode("ascii")
    return int(hashlib.sha256(token).hexdigest()[:8], 16) % FOLD_COUNT


def _block(x: float, y: float) -> tuple[int, int]:
    return math.floor(x / SPATIAL_BLOCK_METERS), math.floor(y / SPATIAL_BLOCK_METERS)


def _summarize_source(rows: list[dict[str, Any]]) -> dict[str, Any]:
    targets = ("species", "age")
    result: dict[str, Any] = {
        "rows": len(rows),
        "classes": {},
        "spatial_blocks_5km": len({_block(row["x"], row["y"]) for row in rows}),
        "class_group_support_5km": {},
        "folds": [],
    }
    for target in targets:
        counts = Counter(str(row[target]) for row in rows)
        group_support: dict[str, set[tuple[int, int]]] = defaultdict(set)
        for row in rows:
            group_support[str(row[target])].add(_block(row["x"], row["y"]))
        result["classes"][target] = dict(sorted(counts.items()))
        result["class_group_support_5km"][target] = {
            label: len(groups) for label, groups in sorted(group_support.items())
        }

    for fold in range(FOLD_COUNT):
        validation = [row for row in rows if _fold_for_block(*_block(row["x"], row["y"])) == fold]
        validation_buckets: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
        for row in validation:
            bucket = (
                math.floor(row["x"] / FOOTPRINT_GUARD_METERS),
                math.floor(row["y"] / FOOTPRINT_GUARD_METERS),
            )
            validation_buckets[bucket].append(row)
        train_after_guard: list[dict[str, Any]] = []
        buffer_removed = 0
        for row in rows:
            if _fold_for_block(*_block(row["x"], row["y"])) == fold:
                continue
            bx = math.floor(row["x"] / FOOTPRINT_GUARD_METERS)
            by = math.floor(row["y"] / FOOTPRINT_GUARD_METERS)
            overlaps = any(
                abs(row["x"] - other["x"]) < FOOTPRINT_GUARD_METERS
                and abs(row["y"] - other["y"]) < FOOTPRINT_GUARD_METERS
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for other in validation_buckets.get((bx + dx, by + dy), ())
            )
            if overlaps:
                buffer_removed += 1
            else:
                train_after_guard.append(row)
        all_labels = {target: sorted({str(row[target]) for row in rows}) for target in targets}
        validation_counts = {
            target: {
                label: sum(str(row[target]) == label for row in validation)
                for label in all_labels[target]
            }
            for target in targets
        }
        train_class_counts = {
            target: {
                label: sum(str(row[target]) == label for row in train_after_guard)
                for label in all_labels[target]
            }
            for target in targets
        }
        groups = {_block(row["x"], row["y"]) for row in validation}
        fold_payload = {
            "fold": fold,
            "validation_rows": len(validation),
            "validation_5km_blocks": len(groups),
            "train_rows_after_200m_sensor_footprint_guard": len(train_after_guard),
            "train_rows_removed_by_200m_guard": buffer_removed,
            "validation_class_counts": validation_counts,
            "train_class_counts_after_guard": train_class_counts,
        }
        split_rows = []
        for row in sorted(rows, key=lambda item: (item["sample_id"], item["source"])):
            row_fold = _fold_for_block(*_block(row["x"], row["y"]))
            if row_fold == fold:
                disposition = "validation"
            elif _near_validation(row, validation_buckets):
                disposition = "buffer-excluded"
            else:
                disposition = "train"
            split_rows.append(f"{row['sample_id']}|{row['source']}|{disposition}")
        fold_payload["split_hash"] = hashlib.sha256(
            "\n".join(split_rows).encode("utf-8")
        ).hexdigest()
        result["folds"].append(fold_payload)
    return result


def _near_validation(
    row: dict[str, Any], validation_buckets: dict[tuple[int, int], list[dict[str, Any]]]
) -> bool:
    bx = math.floor(row["x"] / FOOTPRINT_GUARD_METERS)
    by = math.floor(row["y"] / FOOTPRINT_GUARD_METERS)
    return any(
        abs(row["x"] - other["x"]) < FOOTPRINT_GUARD_METERS
        and abs(row["y"] - other["y"]) < FOOTPRINT_GUARD_METERS
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for other in validation_buckets.get((bx + dx, by + dy), ())
    )


def audit(train_list: Path, geojson_zip: Path) -> dict[str, Any]:
    hashes = {path.name: _hash_file(path) for path in (train_list, geojson_zip)}
    for name, expected in EXPECTED_FILES.items():
        observed = hashes[name]
        if observed["bytes"] != expected["bytes"] or observed["md5"] != expected["md5"]:
            raise ValueError(f"{name} does not match pinned Zenodo version {RECORD_VERSION}")

    filenames = train_list.read_text(encoding="utf-8").splitlines()
    if len(filenames) != len(set(filenames)):
        raise ValueError("publisher TRAIN filename list contains duplicates")
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for filename in filenames:
        parsed = parse_train_filename(filename)
        key = (parsed["sample_id"], parsed["source"])
        if key in rows:
            raise ValueError(f"duplicate TRAIN source identity {key}")
        rows[key] = {**parsed, "filename": filename}

    with zipfile.ZipFile(geojson_zip) as archive:
        names = set(archive.namelist())
        if names != set(GEOJSON_ENTRIES) | {"geojson/"}:
            raise ValueError("unexpected GeoJSON archive members")
        coordinate_references = set()
        for name, expected in GEOJSON_ENTRIES.items():
            info = archive.getinfo(name)
            if info.file_size != expected["bytes"]:
                raise ValueError(f"unexpected expanded size for {name}")
            payload = archive.read(name)
            coordinate_references.add(_crs_from_header(payload))
            seen: set[tuple[str, str]] = set()
            for chunk in iter_geojson_feature_chunks(payload):
                feature = _feature_safe_fields(chunk)
                if feature is None:
                    continue
                source = (
                    "BI"
                    if feature["source"] == "BI_NLF"
                    else "WEFL"
                    if feature["source"] == "WEFL_NLF"
                    else None
                )
                if source is None:
                    raise ValueError(f"unknown TRAIN SOURCE {feature['source']!r}")
                key = (feature["sample_id"], source)
                if key not in rows:
                    raise ValueError(
                        f"TRAIN GeoJSON identity is not in publisher TRAIN list: {key}"
                    )
                if key in seen:
                    raise ValueError(f"duplicate TRAIN GeoJSON identity in {name}: {key}")
                seen.add(key)
                row = rows[key]
                geometry = feature["geometry"]
                x0, y0, x1, y1 = _bounds(geometry)
                if name.endswith("p.GeoJSON"):
                    if geometry["type"] != "Point":
                        raise ValueError("point geometry entry contains a non-point feature")
                    row["x"], row["y"] = x0, y0
                else:
                    extent = GEOJSON_ENTRIES[name]["extent_m"]
                    if geometry["type"] != "Polygon":
                        raise ValueError(f"{name} contains a non-polygon feature")
                    if not math.isclose(x1 - x0, extent, abs_tol=1e-5) or not math.isclose(
                        y1 - y0, extent, abs_tol=1e-5
                    ):
                        raise ValueError(f"unexpected patch extent in {name}")
                    if not math.isclose((x0 + x1) / 2, row["x"], abs_tol=1e-5) or not math.isclose(
                        (y0 + y1) / 2, row["y"], abs_tol=1e-5
                    ):
                        raise ValueError(f"patch center does not match TRAIN point in {name}")
                    row.setdefault("patch_extents_m", {})[name] = [x1 - x0, y1 - y0]
            if len(seen) != len(rows):
                raise ValueError(
                    f"TRAIN geometry count mismatch in {name}: {len(seen)} != {len(rows)}"
                )
        if coordinate_references != {EXPECTED_CRS}:
            raise ValueError(f"unexpected or inconsistent GeoJSON CRS: {coordinate_references}")

    if any(
        "x" not in row or "patch_extents_m" not in row or len(row["patch_extents_m"]) != 2
        for row in rows.values()
    ):
        raise ValueError("one or more TRAIN rows have incomplete geometry")
    by_source = {
        source: _summarize_source([row for row in rows.values() if row["source"] == source])
        for source in ("BI", "WEFL")
    }
    return {
        "schema_version": 1,
        "scope": (
            "TRAIN filename list and TRAIN GeoJSON features only; no media, labels.zip, "
            "publisher test list, or test feature properties"
        ),
        "source": {
            "name": "TreeSatAI Benchmark Archive",
            "record_url": RECORD_URL,
            "version": RECORD_VERSION,
            "license": "CC BY 4.0 as listed by Zenodo",
        },
        "input_hashes": hashes,
        "train_rows": len(rows),
        "unique_train_source_identities": len(rows),
        "coordinate_reference": EXPECTED_CRS,
        "class_counts_by_source": by_source,
        "spatial_screen": {
            "group_proxy": (
                f"{SPATIAL_BLOCK_METERS} m coordinate grid; not a publisher stand/site identity"
            ),
            "folds": FOLD_COUNT,
            "assignment": "SHA-256 of integer grid-cell coordinates modulo five",
            "overlap_guard": (
                "exclude train rows whose 200 m square footprint overlaps "
                "a held-out 200 m square footprint"
            ),
            "limitation": (
                "official geometry exposes sampled point/patch footprints, not a stable "
                "underlying stand/polygon identity; fold blocks are conservative "
                "spatial proxies only"
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--geojson-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.train_list, args.geojson_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "train_rows": result["train_rows"],
                "sources": {
                    key: value["rows"] for key, value in result["class_counts_by_source"].items()
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
