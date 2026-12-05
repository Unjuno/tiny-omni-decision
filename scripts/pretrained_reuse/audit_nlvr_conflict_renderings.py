"""Fetch and integrity-check only the rendered NLVR v1 TRAIN label conflicts."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

PINNED_REVISION = "18924841aa96d519cfb8584f0945350f07a6d860"
PINNED_TRAIN_JSON_SHA256 = "4232e234aa1a9765206c578e60b370230d9ec07517a2b0d8973acc0176c399e2"
PINNED_TRAIN_TREE_SHA = "59c841ba74f0182b85c428e97f6f4b69c8846ffd"
EXPECTED_CONFLICT_IDS = frozenset(
    {
        "2063-1",
        "2063-2",
        "2087-1",
        "2087-2",
        "2167-1",
        "2167-2",
        "2213-1",
        "2213-2",
        "2274-1",
        "2274-2",
        "2938-1",
        "2938-2",
        "3296-1",
        "3296-2",
        "3574-1",
        "3574-3",
        "3667-1",
        "3667-2",
        "3799-1",
        "3799-2",
        "3802-1",
        "3802-2",
    }
)
RAW_BASE = f"https://raw.githubusercontent.com/lil-lab/nlvr/{PINNED_REVISION}/nlvr/train/"


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _git_blob_oid(content: bytes) -> str:
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("every TRAIN JSONL row must be an object")
    return rows


def _validate_inputs(
    train_json: Path, train_tree: Path, audit_receipt: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    digest = hashlib.sha256(train_json.read_bytes()).hexdigest()
    if digest != PINNED_TRAIN_JSON_SHA256:
        raise ValueError("TRAIN JSONL does not match the pinned publisher revision")

    tree_data = json.loads(train_tree.read_text(encoding="utf-8"))
    if tree_data.get("sha") != PINNED_TRAIN_TREE_SHA or tree_data.get("truncated") is not False:
        raise ValueError("image tree is not the complete pinned TRAIN tree")
    tree = {
        entry["path"]: entry
        for entry in tree_data.get("tree", [])
        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
    }

    audit = json.loads(audit_receipt.read_text(encoding="utf-8"))
    if audit.get("source", {}).get("train_json_sha256") != PINNED_TRAIN_JSON_SHA256:
        raise ValueError("conflict audit does not reference the pinned TRAIN JSONL")
    conflicts = audit.get("label_conflicts")
    if not isinstance(conflicts, list) or len(conflicts) != 11:
        raise ValueError("expected the 11 conflicts from the pinned TRAIN audit")
    conflict_ids = {
        sample_id
        for conflict in conflicts
        for sample_id in conflict.get("sample_ids", [])
    }
    if conflict_ids != EXPECTED_CONFLICT_IDS:
        raise ValueError("conflict IDs differ from the frozen 11-case review scope")

    rows = {row.get("identifier"): row for row in _read_jsonl(train_json)}
    if not EXPECTED_CONFLICT_IDS.issubset(rows):
        raise ValueError("one or more conflict rows are missing from TRAIN JSONL")
    return rows, tree, conflicts


def fetch_and_verify(
    train_json: Path,
    train_tree: Path,
    audit_receipt: Path,
    output_dir: Path,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Save 6 publisher-rendered permutations per frozen conflict row, fail closed."""
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_dir}")
    if not output_dir.parent.is_dir():
        raise FileNotFoundError("output parent directory must already exist")

    rows, tree, conflicts = _validate_inputs(train_json, train_tree, audit_receipt)
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(
        prefix="nlvr-conflict-review-", dir=output_dir.parent
    ) as staging:
        staging_path = Path(staging)

        def sort_key(value: str) -> tuple[int, int]:
            return tuple(map(int, value.split("-")))

        for identifier in sorted(EXPECTED_CONFLICT_IDS, key=sort_key):
            row = rows[identifier]
            directory = str(row.get("directory", ""))
            if not directory.isdigit():
                raise ValueError(f"invalid image directory for {identifier}")
            for permutation in range(6):
                filename = f"train-{identifier}-{permutation}.png"
                relative = f"images/{directory}/{filename}"
                entry = tree.get(relative)
                if not entry or entry.get("type") != "blob":
                    raise ValueError(f"pinned image tree is missing {relative}")
                url = RAW_BASE + relative
                request = urllib.request.Request(
                    url, headers={"User-Agent": "tiny-omni-decision-data-audit"}
                )
                with opener(request, timeout=30) as response:
                    content = response.read()
                if len(content) != entry.get("size"):
                    raise ValueError(f"download size mismatch for {relative}")
                actual_oid = _git_blob_oid(content)
                if actual_oid != entry.get("sha"):
                    raise ValueError(f"Git blob hash mismatch for {relative}")
                target = staging_path / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                records.append(
                    {
                        "sample_id": identifier,
                        "permutation": permutation,
                        "relative_path": relative,
                        "bytes": len(content),
                        "git_blob_oid": actual_oid,
                        "sha256": _sha256_bytes(content),
                    }
                )

        receipt = {
            "format": "nlvr_train_conflict_rendering_audit_v1",
            "source_revision": PINNED_REVISION,
            "train_json_sha256": PINNED_TRAIN_JSON_SHA256,
            "train_tree_sha": PINNED_TRAIN_TREE_SHA,
            "source_scope": (
                "TRAIN images for the frozen 11 same-sentence/same-scene conflict cases only"
            ),
            "official_dev_test_or_sealed_audit_accessed": False,
            "conflict_groups": len(conflicts),
            "sample_rows": len(EXPECTED_CONFLICT_IDS),
            "image_files": len(records),
            "total_bytes": sum(item["bytes"] for item in records),
            "images": records,
        }
        (staging_path / "rendering-integrity-receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staging_path.rename(output_dir)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--train-tree", type=Path, required=True)
    parser.add_argument("--audit-receipt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = fetch_and_verify(args.train_json, args.train_tree, args.audit_receipt, args.output_dir)
    print(json.dumps({key: value for key, value in result.items() if key != "images"}, indent=2))


if __name__ == "__main__":
    main()
