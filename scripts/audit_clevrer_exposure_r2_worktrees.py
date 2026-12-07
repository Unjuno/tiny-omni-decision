"""Inventory CLEVRER TRAIN scene references in selected R2 worktrees only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PINNED_SOURCE = "MIT-IBM/CLEVRER@98b842082ba4f7c18b6b9e3f39145871782a65ef"
BLOCKED_COMPONENTS = {
    "test", "tests", "sealed", "audit", "audits", "holdout", "holdouts",
    "heldout", "eval", "evals", "evaluation", "evaluations", "blind", "testdata",
    "env", "venv", "site-packages",
}
EXCLUDED_DIRECTORY_NAMES = {
    ".git", ".venv", "venv", "env", "feature-env", "site-packages",
    "node_modules", "__pycache__",
}
TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".tsv", ".txt", ".yaml", ".yml"}
SCENE_PATTERN = re.compile(
    rb"clevrer[:_-]train[:_-](?:scene[:_-])?0*(\d+)", re.IGNORECASE
)
DEFAULT_ROOTS = [
    Path(r"C:\CodexWorktrees\pretrained-reuse-world-representation-20261206"),
    Path(r"C:\CodexWorktrees\clevrer-coverage-1024"),
    Path(r"C:\CodexWorktrees\clevrer-synthetic-av-followup-20261022"),
    Path(r"C:\CodexWorktrees\r2-clevrer-fresh-reasoning-20261021"),
    Path(r"C:\CodexWorktrees\textfree-video-coverage"),
    Path(r"C:\CodexWorktrees\textfree-video-coverage-v2"),
    Path(r"C:\CodexWorktrees\pretrained-reuse-omni"),
    Path(r"C:\CodexWorktrees\pretrained-reuse-data-next-20261202"),
    Path(r"C:\CodexWorktrees\r2-path-a-recent-results-20261110"),
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _blocked(path: Path) -> bool:
    return any(
        token.lower() in BLOCKED_COMPONENTS
        for component in path.parts
        for token in re.split(r"[-_.]+", component)
        if token
    )


def _scene_id_from_row(row: dict[str, Any]) -> int | None:
    group = str(row.get("scene_group_id", ""))
    match = SCENE_PATTERN.search(group.encode("utf-8", errors="ignore"))
    if match:
        return int(match.group(1))
    source = str(row.get("source", ""))
    split = str(row.get("split", "")).lower()
    value = row.get("scene_index")
    if (source == PINNED_SOURCE and split == "train" and isinstance(value, int)
            and not isinstance(value, bool) and 0 <= value < 10_000):
        return value
    return None


def _walk_text_files(root: Path):
    for current, directories, names in os.walk(root, followlinks=False):
        base = Path(current)
        directories[:] = [
            name for name in directories
            if name.lower() not in EXCLUDED_DIRECTORY_NAMES
            and not _blocked(base / name)
        ]
        if _blocked(base):
            directories[:] = []
            continue
        for name in names:
            path = base / name
            if path.suffix.lower() in TEXT_SUFFIXES and not _blocked(path):
                yield path


def _scan_file(path: Path) -> tuple[set[int], int, int, int, str]:
    payload = path.read_bytes()
    ids = {
        int(match.group(1))
        for match in SCENE_PATTERN.finditer(payload)
        if int(match.group(1)) < 10_000
    }
    malformed = rows = 0
    if path.suffix.lower() == ".jsonl":
        for line in payload.splitlines():
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                malformed += 1
                continue
            if not isinstance(row, dict):
                continue
            rows += 1
            scene_id = _scene_id_from_row(row)
            if scene_id is not None:
                ids.add(scene_id)
    return ids, rows, malformed, len(payload), hashlib.sha256(payload).hexdigest()


def audit(roots: list[Path], baseline_path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    started_utc = datetime.now(UTC).isoformat()
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_ids = {int(value) for value in baseline.get("scene_ids_seen", [])}
    entries = []
    ids_seen: set[int] = set()
    malformed = parsed_rows = total_bytes = files_scanned = 0
    worktree_states = {}
    for root in roots:
        root = root.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"worktree root not found: {root}")
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, encoding="utf-8"
        ).strip()
        status_text = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"],
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        worktree_states[str(root)] = {
            "commit": commit,
            "dirty_entry_count": len(status_text.splitlines()),
            "status_sha256": hashlib.sha256(status_text.encode("utf-8")).hexdigest(),
        }
        for path in sorted(_walk_text_files(root)):
            file_ids, row_count, malformed_count, payload_size, digest = _scan_file(path)
            relative = path.relative_to(root).as_posix()
            entries.append({
                "worktree": str(root),
                "path": relative,
                "bytes": payload_size,
                "sha256": digest,
                "recognized_train_scene_ids": sorted(file_ids),
                "jsonl_rows": row_count,
                "malformed_jsonl_lines": malformed_count,
            })
            ids_seen.update(file_ids)
            parsed_rows += row_count
            malformed += malformed_count
            total_bytes += payload_size
            files_scanned += 1
    new_ids = sorted(ids_seen - baseline_ids)
    return {
        "id": "clevrer-r2-worktree-exposure-inventory-20261207",
        "status": "PASS_TARGETED_WORKTREE_METADATA_SCAN",
        "scope": (
            "Selected local R2 worktrees only; test(s)/sealed/audit(s)/holdout(s)/"
            "heldout/eval(s)/evaluation(s)/blind/testdata path components and virtual "
            "environments/package directories are excluded. No media, metrics, model "
            "weights, or protected split files opened."
        ),
        "source_revision": PINNED_SOURCE,
        "worktree_states": worktree_states,
        "worktree_count": len(roots),
        "metadata_file_count": files_scanned,
        "metadata_bytes_read": total_bytes,
        "jsonl_rows_parsed": parsed_rows,
        "malformed_jsonl_lines": malformed,
        "unique_train_scene_ids_seen": len(ids_seen),
        "train_scene_ids_seen": sorted(ids_seen),
        "baseline_summary_path": str(baseline_path),
        "baseline_summary_sha256": _sha256_file(baseline_path),
        "new_ids_vs_artifact_inventory": new_ids,
        "new_ids_count_vs_artifact_inventory": len(new_ids),
        "remaining_count_upper_bound": 10_000 - len(baseline_ids | ids_seen),
        "entries": entries,
        "started_utc": started_utc,
        "runtime_seconds": time.perf_counter() - started,
        "python_version": sys.version,
        "optimizer_updates": 0,
        "gpu_used": False,
        "sealed_audit_loaded": False,
        "goal_complete": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path(
            r"C:\CodexArtifacts\pretrained-reuse-r2\clevrer-train-exposure-inventory-20261207-attempt-04\summary.json"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite exposure audit: {args.output}")
    result = audit(args.root or DEFAULT_ROOTS, args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in result.items() if key != "entries"},
                     sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
