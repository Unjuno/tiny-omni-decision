"""Conservatively inventory CLEVRER train-scene IDs in safe local metadata only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

PINNED_SOURCE = (
    "MIT-IBM/CLEVRER@98b842082ba4f7c18b6b9e3f39145871782a65ef"
)
BLOCKED_COMPONENTS = {
    "test", "tests", "sealed", "audit", "audits", "holdout", "holdouts",
    "heldout", "eval", "evals", "evaluation", "evaluations", "blind", "testdata",
    "env", "venv", "site-packages",
}
EXCLUDED_DIRECTORY_NAMES = {
    ".git", ".venv", "venv", "env", "feature-env", "site-packages",
    "node_modules", "__pycache__",
}
TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".tsv", ".txt"}
INVENTORY_RECEIPT_PREFIX = "clevrer-train-exposure-inventory-"
SCENE_PATTERN = re.compile(
    rb"clevrer[:_-]train[:_-](?:scene[:_-])?0*(\d+)", re.IGNORECASE
)


def path_is_excluded(path: Path) -> bool:
    """Exclude protected split directories by path-component token."""
    return any(
        token.lower() in BLOCKED_COMPONENTS
        for component in path.parts
        for token in re.split(r"[-_.]+", component)
        if token
    )


def is_inventory_receipt_dir(path: Path) -> bool:
    """Keep this audit's baseline and prior outputs out of its own scan."""
    return path.name.lower().startswith(INVENTORY_RECEIPT_PREFIX)


def train_scene_from_row(row: dict[str, Any]) -> int | None:
    """Extract a train scene ID only from recognized identity fields."""
    group_id = str(row.get("scene_group_id", ""))
    match = SCENE_PATTERN.search(group_id.encode("utf-8", errors="ignore"))
    if match:
        scene_id = int(match.group(1))
    else:
        source = str(row.get("source", ""))
        split = str(row.get("split", "")).lower()
        value = row.get("scene_index")
        if (
            source not in ("", PINNED_SOURCE)
            or split != "train"
            or not isinstance(value, int)
            or isinstance(value, bool)
        ):
            return None
        scene_id = value
    return scene_id if 0 <= scene_id < 10_000 else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory(root: Path) -> tuple[list[dict[str, Any]], set[int], int, int, int]:
    files: list[Path] = []
    for top in sorted(root.iterdir()):
        if (
            not top.is_dir()
            or "clevrer" not in top.name.lower()
            or is_inventory_receipt_dir(top)
            or path_is_excluded(top)
            or top.name.lower() in EXCLUDED_DIRECTORY_NAMES
        ):
            continue
        for current, directories, names in os.walk(top, onerror=lambda _error: None):
            current_path = Path(current)
            directories[:] = [
                name for name in directories
                if name.lower() not in EXCLUDED_DIRECTORY_NAMES
                and not path_is_excluded(current_path / name)
            ]
            files.extend(
                current_path / name
                for name in names
                if (current_path / name).suffix.lower() in TEXT_SUFFIXES
                and not path_is_excluded(current_path / name)
            )

    entries: list[dict[str, Any]] = []
    scene_ids: set[int] = set()
    total_bytes = jsonl_rows = malformed_jsonl_lines = 0
    for path in sorted(set(files)):
        payload = path.read_bytes()
        total_bytes += len(payload)
        file_ids: set[int] = set()
        for match in SCENE_PATTERN.finditer(payload):
            scene_id = int(match.group(1))
            if 0 <= scene_id < 10_000:
                scene_ids.add(scene_id)
                file_ids.add(scene_id)
        row_count = 0
        if path.suffix.lower() == ".jsonl":
            for line in payload.splitlines():
                try:
                    row = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    malformed_jsonl_lines += 1
                    continue
                if not isinstance(row, dict):
                    continue
                row_count += 1
                scene_id = train_scene_from_row(row)
                if scene_id is not None:
                    scene_ids.add(scene_id)
                    file_ids.add(scene_id)
            jsonl_rows += row_count
        entries.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "jsonl_rows": row_count,
                "recognized_scene_ids": len(file_ids),
            }
        )
    return entries, scene_ids, total_bytes, jsonl_rows, malformed_jsonl_lines


def audit(root: Path, baseline_path: Path) -> dict[str, Any]:
    root = root.resolve()
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_ids = {int(value) for value in baseline.get("scene_ids_seen", [])}
    entries, scene_ids, total_bytes, jsonl_rows, malformed = _inventory(root)
    inventory_text = "\n".join(
        f"{item['path']}\t{item['bytes']}\t{item['sha256']}" for item in entries
    )
    new_ids = sorted(scene_ids - baseline_ids)
    baseline_ids_missing = sorted(baseline_ids - scene_ids)
    return {
        "schema_version": 1,
        "scope": (
            "Metadata text under CLEVRER-named top-level artifact directories; "
            "test(s)/sealed/audit(s)/holdout(s)/heldout/eval(s)/evaluation(s)/blind/testdata "
            "path components and virtual-environment/package directories are excluded. "
            "No media payloads or metric values are analyzed."
        ),
        "source_revision": PINNED_SOURCE,
        "official_train_scene_count_reference": 10_000,
        "metadata_file_count": len(entries),
        "metadata_bytes_read": total_bytes,
        "jsonl_rows_parsed": jsonl_rows,
        "malformed_jsonl_lines": malformed,
        "unique_train_scene_ids_seen": len(scene_ids),
        "scene_ids_seen": sorted(scene_ids),
        "new_scene_ids_vs_baseline_count": len(new_ids),
        "new_scene_ids_vs_baseline": new_ids,
        "baseline_scene_ids_missing_count": len(baseline_ids_missing),
        "all_baseline_scene_ids_present": not baseline_ids_missing,
        "unseen_count_upper_bound": 10_000 - len(scene_ids),
        "baseline_summary_path": str(baseline_path),
        "baseline_summary_sha256": _sha256(baseline_path),
        "metadata_inventory_sha256": hashlib.sha256(inventory_text.encode()).hexdigest(),
        "test_sealed_audit_holdout_evaluation_paths_opened": False,
        "media_opened": False,
        "metric_values_used": False,
        "entries": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(r"C:\CodexArtifacts\pretrained-reuse-r2")
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path(
            r"C:\CodexArtifacts\pretrained-reuse-r2\clevrer-train-exposure-inventory-20261104\summary.json"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite inventory: {args.output}")
    result = audit(args.root, args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in {"entries", "scene_ids_seen", "new_scene_ids_vs_baseline"}
            },
            sort_keys=True,
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
