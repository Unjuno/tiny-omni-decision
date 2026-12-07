"""Audit BigEarthNet v2 metadata for parent-scene split overlap.

Only ``patch_id`` and ``split`` are read. Label and media columns are never
loaded. The script is intentionally offline: provide the separately obtained,
SHA-pinned official metadata parquet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

SOURCE_REVISION = "BigEarthNet-v2.0.0"
METADATA_URL = "https://zenodo.org/records/10891137/files/metadata.parquet?download=1"
METADATA_SHA256 = "408911df2da7092da9ecc72071972a808ec486ba09f6cb048f7716793d14ded6"
SPLITS = ("train", "validation", "test")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parent_scene(patch_id: str) -> str:
    """Strip the final row/column patch coordinates from an S2 patch ID."""
    try:
        parent, row, column = patch_id.rsplit("_", 2)
        int(row)
        int(column)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid BigEarthNet patch ID: {patch_id!r}") from exc
    if not parent.startswith(("S2A_", "S2B_")):
        raise ValueError(f"unexpected Sentinel-2 patch ID: {patch_id!r}")
    return parent


def audit_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    split_rows = {split: 0 for split in SPLITS}
    split_scenes: dict[str, set[str]] = {split: set() for split in SPLITS}
    seen_patch_splits: dict[str, str] = {}
    for row in rows:
        patch_id = str(row["patch_id"])
        split = str(row["split"])
        if split not in split_rows:
            raise ValueError(f"unexpected split: {split!r}")
        previous = seen_patch_splits.setdefault(patch_id, split)
        if previous != split:
            raise ValueError(f"patch ID occurs in multiple splits: {patch_id}")
        split_rows[split] += 1
        split_scenes[split].add(_parent_scene(patch_id))

    overlaps: dict[str, int] = {}
    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            overlaps[f"{left}__{right}"] = len(split_scenes[left] & split_scenes[right])

    return {
        "rows_by_split": split_rows,
        "unique_parent_s2_scenes_by_split": {
            split: len(split_scenes[split]) for split in SPLITS
        },
        "parent_s2_scene_overlap_by_split_pair": overlaps,
        "validation_scenes_all_overlap_train": (
            bool(split_scenes["validation"])
            and split_scenes["validation"] <= split_scenes["train"]
        ),
        "test_scenes_all_overlap_train": (
            bool(split_scenes["test"]) and split_scenes["test"] <= split_scenes["train"]
        ),
    }


def audit_parquet(path: Path) -> dict[str, Any]:
    digest = _sha256(path)
    if digest != METADATA_SHA256:
        raise ValueError(f"metadata SHA-256 mismatch: {digest}")

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("pyarrow is required to read the pinned parquet") from exc

    parquet = pq.ParquetFile(path)
    required = {"patch_id", "split"}
    if not required.issubset(parquet.schema.names):
        raise ValueError("metadata parquet is missing patch_id or split")
    table = pq.read_table(path, columns=["patch_id", "split"])
    result = audit_rows(table.to_pylist())
    return {
        "schema_version": 1,
        "source_revision": SOURCE_REVISION,
        "source_url": METADATA_URL,
        "metadata_sha256": digest,
        "metadata_bytes": path.stat().st_size,
        "metadata_rows": parquet.metadata.num_rows,
        "columns_read": ["patch_id", "split"],
        "labels_or_media_read": False,
        **result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_parquet(args.metadata)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
