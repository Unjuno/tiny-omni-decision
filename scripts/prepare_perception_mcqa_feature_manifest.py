"""Bind the frozen MCQA corpus to verified, split-matched video assets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from scripts.acquire_perception_mcqa_video_media import _validate_plan, sha256_ids


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_feature_manifest(
    *, corpus_root: Path, acquisition_root: Path, media_plan_path: Path, output_path: Path
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"fresh feature manifest required: {output_path}")
    corpus_manifest_path = corpus_root / "manifest.json"
    corpus = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    if corpus.get("format") != "perception_test_video_text_mcqa_corpus_v1":
        raise ValueError("unexpected frozen corpus format")
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    expected_ids: dict[str, set[str]] = {}
    for split, filename in (("train", "train.jsonl"), ("validation", "validation.jsonl")):
        path = corpus_root / filename
        if sha256_file(path) != corpus["records"][split]["sha256"]:
            raise ValueError(f"frozen {split} corpus hash mismatch")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != corpus["records"][split]["count"]:
            raise ValueError(f"frozen {split} corpus row count mismatch")
        ids = {str(row["video_id"]) for row in rows}
        if not rows or not ids:
            raise ValueError(f"frozen {split} corpus is empty")
        rows_by_split[split] = rows
        expected_ids[split] = ids
    if expected_ids["train"] & expected_ids["validation"]:
        raise ValueError("frozen corpus video groups overlap")

    plan = _validate_plan(media_plan_path)
    acquisition = json.loads(
        (acquisition_root / "acquisition_manifest.json").read_text(encoding="utf-8")
    )
    if acquisition.get("status") != "PASS_MEDIA_ACQUISITION":
        raise ValueError("media acquisition is incomplete")
    if acquisition.get("plan_sha256") != plan["plan_sha256"]:
        raise ValueError("acquisition was produced from a different media plan")
    if acquisition.get("source_revision") != corpus["source_revision"]:
        raise ValueError("corpus and media source revisions differ")

    media_rows: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for row in acquisition.get("files", []):
        split = row.get("split")
        video_id = str(row.get("video_id"))
        if split not in media_rows or video_id not in expected_ids[split]:
            raise ValueError("acquisition contains an unexpected split or video ID")
        path = Path(row["path"]).resolve(strict=True)
        if path.stat().st_size != row["bytes"] or sha256_file(path) != row["sha256"]:
            raise ValueError(f"acquired media hash changed: {split}:{video_id}")
        media_rows[split].append(
            {
                "split": split,
                "video_id": video_id,
                "media_path": str(path),
                "media_sha256": row["sha256"],
                "media_bytes": row["bytes"],
            }
        )
    for split in ("train", "validation"):
        found = [row["video_id"] for row in media_rows[split]]
        if len(found) != len(set(found)) or set(found) != expected_ids[split]:
            raise ValueError(f"acquired {split} videos differ from frozen corpus groups")
    train_sha = {row["media_sha256"] for row in media_rows["train"]}
    valid_sha = {row["media_sha256"] for row in media_rows["validation"]}
    if train_sha & valid_sha:
        raise ValueError("train/validation media SHA-256 overlap")

    records = sorted(
        media_rows["train"] + media_rows["validation"],
        key=lambda row: (row["split"], row["video_id"]),
    )
    result = {
        "format": "perception_test_video_text_feature_manifest_v1",
        "source_revision": corpus["source_revision"],
        "corpus_manifest_sha256": sha256_file(corpus_manifest_path),
        "train_corpus_sha256": corpus["records"]["train"]["sha256"],
        "validation_corpus_sha256": corpus["records"]["validation"]["sha256"],
        "media_plan_sha256": plan["plan_sha256"],
        "acquisition_manifest_sha256": sha256_file(acquisition_root / "acquisition_manifest.json"),
        "counts": {
            split: {"videos": len(media_rows[split]), "questions": len(rows_by_split[split])}
            for split in ("train", "validation")
        },
        "video_id_list_sha256_sorted": {
            split: sha256_ids(expected_ids[split]) for split in ("train", "validation")
        },
        "train_validation_video_id_overlap": 0,
        "train_validation_media_sha256_overlap": 0,
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--acquisition-root", type=Path, required=True)
    parser.add_argument("--media-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_feature_manifest(
        corpus_root=args.corpus_root,
        acquisition_root=args.acquisition_root,
        media_plan_path=args.media_plan,
        output_path=args.output,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
