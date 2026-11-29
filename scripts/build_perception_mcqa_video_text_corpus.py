"""Freeze an exposure-filtered Perception Test video-plus-text MCQA corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from scripts.acquire_perception_mcqa_video_media import fixed_selection, sha256_ids
from scripts.audit_perception_mcqa_data_quality import (
    SOURCE_REVISION,
    TRAIN_SHA256,
    VALID_SHA256,
    _load_pinned_split,
    collect_prior_exposure_ids,
)


def records_for_split(
    annotations: dict[str, Any], selected_video_ids: list[str], split: str
) -> list[dict[str, Any]]:
    records = []
    for video_id in selected_video_ids:
        entry = annotations[video_id]
        metadata = entry["metadata"]
        if metadata.get("video_id") != video_id or metadata.get("split") != split:
            raise ValueError(f"annotation metadata disagrees with key {video_id}")
        for question in entry.get("mc_question", []):
            options = question.get("options")
            answer_id = question.get("answer_id")
            if (
                not isinstance(options, list)
                or len(options) != 3
                or not all(isinstance(option, str) and option.strip() for option in options)
                or not isinstance(answer_id, int)
                or isinstance(answer_id, bool)
                or not 0 <= answer_id < len(options)
            ):
                raise ValueError(f"invalid MCQA options/answer in {video_id}")
            records.append(
                {
                    "sample_id": f"{video_id}:{question['id']}",
                    "video_id": video_id,
                    "source_video_id": video_id,
                    "question_id": question["id"],
                    "question": question["question"],
                    "options": options,
                    "target": answer_id,
                    "reasoning_type": question["reasoning"],
                    "area": question["area"],
                    "tags": question["tag"],
                    "frame_rate": metadata["frame_rate"],
                    "num_frames": metadata["num_frames"],
                    "source_split": split,
                }
            )
    sample_ids = [record["sample_id"] for record in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"duplicate question IDs in {split}")
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    with path.open("xb") as stream:
        for record in records:
            line = (json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n").encode()
            stream.write(line)
            digest.update(line)
    return digest.hexdigest()


def freeze_corpus(
    *, source_root: Path, artifact_roots: list[Path], output_root: Path
) -> dict[str, Any]:
    if output_root.exists():
        raise FileExistsError(f"fresh output root required: {output_root}")
    train = _load_pinned_split(source_root, "train", TRAIN_SHA256)
    valid = _load_pinned_split(source_root, "valid", VALID_SHA256)
    exposed: set[str] = set()
    scans = []
    for root in artifact_roots:
        ids, counts = collect_prior_exposure_ids(root)
        exposed.update(ids & set(valid))
        scans.append({"root": str(root), **counts})
    selection = fixed_selection(set(train), set(valid), exposed)
    train_records = records_for_split(train, selection["train"], "train")
    valid_records = records_for_split(valid, selection["validation"], "valid")
    train_groups = set(selection["train"])
    valid_groups = set(selection["validation"])
    if train_groups & valid_groups:
        raise ValueError("train/validation video overlap")

    output_root.mkdir(parents=True)
    train_hash = _write_jsonl(output_root / "train.jsonl", train_records)
    valid_hash = _write_jsonl(output_root / "validation.jsonl", valid_records)
    manifest = {
        "format": "perception_test_video_text_mcqa_corpus_v1",
        "source_revision": SOURCE_REVISION,
        "source_annotation_sha256": {"train": TRAIN_SHA256, "validation": VALID_SHA256},
        "selection": "all official train groups; all exact-ID-unexposed official validation groups",
        "exposure_scans": scans,
        "split_integrity": {
            "train_video_groups": len(train_groups),
            "validation_video_groups": len(valid_groups),
            "video_id_overlap": len(train_groups & valid_groups),
            "train_video_ids_sha256_sorted": sha256_ids(train_groups),
            "validation_video_ids_sha256_sorted": sha256_ids(valid_groups),
        },
        "records": {
            "train": {"count": len(train_records), "sha256": train_hash},
            "validation": {"count": len(valid_records), "sha256": valid_hash},
        },
        "label_policy": (
            "preserve upstream answer_id and all three options; no filtering or relabeling"
        ),
        "known_limitations": [
            "Exact video IDs are filtered; parent script/participant independence is unknown.",
            "Question templates overlap completely between train and validation.",
            "Three clean validation questions contain duplicate normalized options.",
            "Row-level answer-to-video correctness has not been independently human-verified.",
            "The selected validation is development data, not a blind audit.",
        ],
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            freeze_corpus(
                source_root=args.source_root,
                artifact_roots=args.artifact_root,
                output_root=args.output_root,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
