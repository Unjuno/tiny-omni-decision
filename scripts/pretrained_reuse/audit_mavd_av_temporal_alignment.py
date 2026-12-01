"""Audit clip-level MAVD class co-presence against observed event times."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

CLASSES = ("car", "bus", "motorbike", "truck")


def audit_temporal_alignment(
    video_rows: Iterable[Mapping[str, str]],
    audio_rows: Iterable[Mapping[str, str]],
) -> dict:
    """Compare visible frame times with audio label intervals for MAVD clips.

    A match only means the same class is observed in both annotations at a
    compatible time. It does not identify the same physical vehicle.
    """
    video_times: dict[tuple[str, str], list[float]] = defaultdict(list)
    clips: set[str] = set()
    for row in video_rows:
        if row.get("subset", "").strip().lower() != "mavd":
            continue
        clip = row["filename"].strip()
        clips.add(clip)
        label = row["label"].strip().lower()
        if label in CLASSES and float(row["visibility"]) >= 1.0:
            video_times[(clip, label)].append(float(row["time"]))

    audio_intervals: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    non_identifiable_rows = 0
    selected_audio_rows = 0
    for row in audio_rows:
        clip = row["filename"].strip()
        label = row["label"].strip().lower()
        if clip not in clips or label not in CLASSES:
            continue
        selected_audio_rows += 1
        if row.get("non_identifiable_vehicle_sound", "0").strip().lower() in {
            "1",
            "true",
            "yes",
        }:
            non_identifiable_rows += 1
        start, end = float(row["start"]), float(row["end"])
        if end < start:
            raise ValueError(f"audio interval ends before it starts: {clip!r}")
        audio_intervals[(clip, label)].append((start, end))

    per_class = {}
    for label in CLASSES:
        video_ids = {clip for clip, cls in video_times if cls == label}
        audio_ids = {clip for clip, cls in audio_intervals if cls == label}
        both_ids = video_ids & audio_ids
        temporal_ids = {
            clip
            for clip in both_ids
            if any(
                start <= timestamp <= end
                for start, end in audio_intervals[(clip, label)]
                for timestamp in video_times[(clip, label)]
            )
        }
        per_class[label] = {
            "visible_video_clips": len(video_ids),
            "audio_labeled_clips": len(audio_ids),
            "both_present_same_clip": len(both_ids),
            "both_present_with_observed_frame_inside_audio_interval": len(temporal_ids),
            "both_present_without_observed_frame_inside_audio_interval": len(
                both_ids - temporal_ids
            ),
        }

    return {
        "mavd_video_clip_count": len(clips),
        "selected_audio_class_rows": selected_audio_rows,
        "selected_audio_non_identifiable_rows": non_identifiable_rows,
        "selected_audio_non_identifiable_fraction": (
            non_identifiable_rows / selected_audio_rows if selected_audio_rows else 0.0
        ),
        "per_class": per_class,
        "interpretation": (
            "observed frame/audio interval overlap is a temporal annotation check, "
            "not same-instance correspondence; missing frame overlap is not proof "
            "that no visual event occurred between sampled frames"
        ),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-annotations", type=Path, required=True)
    parser.add_argument("--audio-annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    report = audit_temporal_alignment(
        _read_csv(args.video_annotations), _read_csv(args.audio_annotations)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
