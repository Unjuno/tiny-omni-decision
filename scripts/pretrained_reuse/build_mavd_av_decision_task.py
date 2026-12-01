"""Build a MAVD-only audio/video class-intersection Decision corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

CLASSES = ("car", "bus", "motorbike", "truck")


def _site_for(location_id: str, metadata_rows: Iterable[Mapping[str, str]]) -> str:
    matches = {
        (row["latitude"].strip(), row["longitude"].strip())
        for row in metadata_rows
        if Path(row["file"]).stem.split("_")[0] == location_id
    }
    if len(matches) != 1:
        raise ValueError(f"expected one physical site for {location_id!r}, found {len(matches)}")
    latitude, longitude = next(iter(matches))
    return f"{latitude},{longitude}"


def build_decision_records(
    video_rows: Iterable[Mapping[str, str]],
    audio_rows: Iterable[Mapping[str, str]],
    metadata_rows: Iterable[Mapping[str, str]],
) -> list[dict]:
    """Join only MAVD video rows to audio intervals and create yes/no options.

    The label means that a candidate traffic class is annotated in both
    modalities somewhere in the same 10-second clip. It does not assert that
    the annotations identify the same physical vehicle instance.
    """
    metadata = list(metadata_rows)
    videos: dict[str, dict] = {}
    for row in video_rows:
        if row.get("subset", "").strip().lower() != "mavd":
            continue
        clip_id = row["filename"].strip()
        item = videos.setdefault(
            clip_id,
            {
                "location_id": row["location_id"].strip(),
                "visible_classes": set(),
            },
        )
        if item["location_id"] != row["location_id"].strip():
            raise ValueError(f"conflicting location IDs for {clip_id!r}")
        label = row["label"].strip().lower()
        if float(row["visibility"]) >= 1.0 and label in CLASSES:
            item["visible_classes"].add(label)

    audio_classes: dict[str, set[str]] = defaultdict(set)
    for row in audio_rows:
        clip_id = row["filename"].strip()
        if clip_id not in videos:
            continue
        label = row["label"].strip().lower()
        if label in CLASSES:
            audio_classes[clip_id].add(label)

    records = []
    for clip_id, item in sorted(videos.items()):
        site = _site_for(item["location_id"], metadata)
        audible = audio_classes[clip_id]
        visible = item["visible_classes"]
        for candidate in CLASSES:
            audio_target = int(candidate in audible)
            video_target = int(candidate in visible)
            records.append(
                {
                    "sample_id": f"{clip_id}::{candidate}",
                    "clip_id": clip_id,
                    "location_id": item["location_id"],
                    "group_id": site,
                    "candidate": candidate,
                    "question": (
                        f"Is a {candidate} event present in both synchronized audio and "
                        "video for this 10-second clip?"
                    ),
                    "options": ["no", "yes"],
                    "audio_target": audio_target,
                    "video_target": video_target,
                    "target": int(audio_target and video_target),
                }
            )
    if not records:
        raise ValueError("no MAVD decision records were built")
    if len({row["sample_id"] for row in records}) != len(records):
        raise ValueError("duplicate sample IDs")
    return records


def leave_one_site_out(records: Iterable[Mapping[str, object]]) -> list[dict]:
    rows = list(records)
    groups = sorted({str(row["group_id"]) for row in rows})
    if len(groups) < 3:
        raise ValueError("at least three independent physical sites are required")
    folds = []
    for held_out in groups:
        validation_ids = sorted(
            str(row["sample_id"]) for row in rows if row["group_id"] == held_out
        )
        train_ids = sorted(str(row["sample_id"]) for row in rows if row["group_id"] != held_out)
        train_groups = {str(row["group_id"]) for row in rows if row["group_id"] != held_out}
        validation_groups = {str(row["group_id"]) for row in rows if row["group_id"] == held_out}
        if train_groups & validation_groups:
            raise ValueError("physical-site group crosses fold")
        folds.append(
            {
                "held_out_group": held_out,
                "train_sample_ids": train_ids,
                "validation_sample_ids": validation_ids,
            }
        )
    held_out_ids = [sample_id for fold in folds for sample_id in fold["validation_sample_ids"]]
    expected_ids = [str(row["sample_id"]) for row in rows]
    if sorted(held_out_ids) != sorted(expected_ids):
        raise ValueError("leave-one-site-out folds do not cover each sample exactly once")
    return folds


def summarize_records(records: list[dict]) -> dict:
    group_counts: dict[str, Counter] = defaultdict(Counter)
    overall = Counter()
    clip_group = {}
    for row in records:
        group = row["group_id"]
        clip_group[row["clip_id"]] = group
        key = f"{row['candidate']}:{'yes' if row['target'] else 'no'}"
        group_counts[group][key] += 1
        overall[key] += 1
    return {
        "decision_count": len(records),
        "clip_count": len(clip_group),
        "physical_site_count": len(group_counts),
        "per_candidate_target_counts": dict(sorted(overall.items())),
        "groups": {
            group: {
                "clip_count": len({row["clip_id"] for row in records if row["group_id"] == group}),
                "decision_count": sum(group_counts[group].values()),
                "target_counts": dict(sorted(group_counts[group].items())),
            }
            for group in sorted(group_counts)
        },
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-annotations", type=Path, required=True)
    parser.add_argument("--audio-annotations", type=Path, required=True)
    parser.add_argument("--source-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output_dir}")
    records = build_decision_records(
        _read_csv(args.video_annotations),
        _read_csv(args.audio_annotations),
        _read_csv(args.source_metadata),
    )
    folds = leave_one_site_out(records)
    args.output_dir.mkdir(parents=True)
    sample_path = args.output_dir / "decision-examples.jsonl"
    with sample_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "source": "Urbansas MAVD subset; CC BY 4.0 annotations; MAVD media only",
        "source_record": "https://zenodo.org/records/6658386",
        "annotation_archive_sha256": (
            "5d1266f040f0ed9379e2396ad185128007b4a178e000d54df1ef8fd427034c50"
        ),
        "video_annotations_sha256": _sha256(args.video_annotations),
        "audio_annotations_sha256": _sha256(args.audio_annotations),
        "mavd_metadata_sha256": _sha256(args.source_metadata),
        "label_definition": (
            "candidate class appears in both audio labels and visible video labels "
            "somewhere in the same 10-second clip"
        ),
        "options": ["no", "yes"],
        "split_policy": (
            "leave-one-physical-site-out; development CV, not sealed audit"
        ),
        **summarize_records(records),
        "folds": [
            {
                "held_out_group": fold["held_out_group"],
                "train_count": len(fold["train_sample_ids"]),
                "validation_count": len(fold["validation_sample_ids"]),
                "train_ids_sha256": hashlib.sha256(
                    "\n".join(fold["train_sample_ids"]).encode()
                ).hexdigest(),
                "validation_ids_sha256": hashlib.sha256(
                    "\n".join(fold["validation_sample_ids"]).encode()
                ).hexdigest(),
            }
            for fold in folds
        ],
        "records_sha256": _sha256(sample_path),
        "original_mavd_test_partition_overlap": (
            "unknown; Urbansas MAVD labels were analyzed across all listed clips, "
            "so this is not a sealed or blind evaluation"
        ),
        "media_accessed": False,
        "tau_annotation_rows_used": False,
        "tau_media_accessed": False,
        "model_loaded": False,
        "training_performed": False,
        "gpu_used": False,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
