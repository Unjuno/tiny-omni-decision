"""Verify AVPS-360 source, class, and 100 ms timing against STARSS23 TRAIN."""

import argparse
import csv
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from scripts.audit_avps360_train_annotations import (
    EXPECTED_ANNOTATION_SHA256,
    EXPECTED_TRAIN_SPLIT_SHA256,
    VIDEO_ID_PATTERN,
    _raw_array_items,
    load_allowlist,
    sha256_file,
)

EXPECTED_METADATA_ZIP_SHA256 = (
    "2fa848545a520b4a9d490459de7f079aa49ae16daf0affc859c016f5146981d6"
)
FRAME_TICK_PATTERN = re.compile(r"frame(\d+)\.jpg$")


def verify_alignment(
    videos: dict[int, dict],
    tracks: list[dict],
    audio_rows: dict[str, list[tuple[int, int, int]]],
) -> dict:
    video_id_to_clip = {video_id: video["clip_stem"] for video_id, video in videos.items()}
    if len(video_id_to_clip) != len(videos):
        raise ValueError("duplicate video identity")
    events = {clip: set(rows) for clip, rows in audio_rows.items()}
    exact_matches = Counter()
    total_labels = Counter()
    clip_counts = Counter()
    source_zero_tracks = 0
    mismatches = 0
    for track in tracks:
        video_id = track.get("video_id")
        if video_id not in video_id_to_clip:
            raise ValueError("track video_id is outside the training allowlist")
        clip = video_id_to_clip[video_id]
        if clip not in events:
            raise ValueError("track has no pinned STARSS23 training annotation member")
        source_idx = track.get("source_idx")
        if not isinstance(source_idx, int) or source_idx < 0:
            raise ValueError("invalid source_idx")
        source_zero_tracks += source_idx == 0
        frame_names = videos[video_id].get("file_names")
        sound_labels = track.get("sound_event_classes")
        masks = track.get("segmentations")
        if not isinstance(frame_names, list) or len(frame_names) != len(sound_labels):
            raise ValueError("frame-name and sound-label arrays are misaligned")
        if len(masks) != len(sound_labels):
            raise ValueError("mask and sound-label arrays are misaligned")
        for frame_name, labels in zip(frame_names, sound_labels, strict=True):
            match = FRAME_TICK_PATTERN.search(frame_name)
            if match is None:
                raise ValueError("unexpected AVPS frame filename")
            tick = int(match.group(1))
            for class_id in labels or []:
                key = (tick, class_id, source_idx)
                total_labels[class_id] += 1
                clip_counts[clip] += 1
                if key in events[clip]:
                    exact_matches[class_id] += 1
                else:
                    mismatches += 1

    total = sum(total_labels.values())
    matched = sum(exact_matches.values())
    return {
        "recordings": len(events),
        "avps_person_tracks": len(tracks),
        "sound_class_track_frames": total,
        "exact_100ms_tick_class_source_matches": matched,
        "unmatched_avps_class_track_frames": mismatches,
        "exact_match_rate": matched / total if total else None,
        "class_track_frame_counts": dict(sorted(total_labels.items())),
        "exact_match_counts_by_class": dict(sorted(exact_matches.items())),
        "tracks_using_non_actor_source_idx_zero": source_zero_tracks,
        "clips_with_matched_track_labels": len(clip_counts),
        "same_second_tolerance_or_rounding_used": False,
    }


def _read_inputs(annotations: Path, metadata_zip: Path, split_path: Path) -> tuple:
    if sha256_file(annotations) != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("pinned AVPS-360 annotations changed")
    if sha256_file(metadata_zip) != EXPECTED_METADATA_ZIP_SHA256:
        raise ValueError("pinned STARSS23 metadata archive changed")
    rows = load_allowlist(split_path)
    allowed = {row["clip"] for row in rows}
    document = annotations.read_text(encoding="utf-8")

    videos = {}
    for raw in _raw_array_items(document, "videos"):
        video = json.loads(raw)
        if video.get("clip_stem") in allowed:
            videos[video["id"]] = video
    if {video["clip_stem"] for video in videos.values()} != allowed:
        raise ValueError("AVPS video metadata does not exactly match the TRAIN allowlist")

    video_ids = set(videos)
    tracks = []
    raw_scanned_nontrain = 0
    for raw in _raw_array_items(document, "annotations"):
        match = VIDEO_ID_PATTERN.search(raw)
        if match is None:
            raise ValueError("annotation has no video_id; cannot safely filter")
        if int(match.group(1)) not in video_ids:
            raw_scanned_nontrain += 1
            continue
        tracks.append(json.loads(raw))

    audio_rows = {}
    with zipfile.ZipFile(metadata_zip) as archive:
        archive_members = set(archive.namelist())
        for row in rows:
            member = row["member"]
            if member not in archive_members or "dev-train" not in member:
                raise ValueError("TRAIN split member is absent or not upstream TRAIN")
            parsed = []
            for values in csv.reader(io.StringIO(archive.read(member).decode("utf-8"))):
                if len(values) != 6:
                    raise ValueError("unexpected STARSS23 metadata row width")
                tick, class_id, source_idx, _azimuth, _elevation, _distance = map(int, values)
                parsed.append((tick, class_id, source_idx))
            audio_rows[row["clip"]] = parsed
    return rows, videos, tracks, audio_rows, raw_scanned_nontrain


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--metadata-zip", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows, videos, tracks, audio_rows, scanned = _read_inputs(
        args.annotations, args.metadata_zip, args.train_split
    )
    report = verify_alignment(videos, tracks, audio_rows)
    report.update(
        {
            "scope": "49 exact frozen STARSS23 TRAIN recordings",
            "avps_sha256": EXPECTED_ANNOTATION_SHA256,
            "starss_metadata_zip_sha256": EXPECTED_METADATA_ZIP_SHA256,
            "train_allowlist_sha256": EXPECTED_TRAIN_SPLIT_SHA256,
            "train_allowlist_rows": len(rows),
            "nonallowlisted_annotation_objects_decoded": 0,
            "nonallowlisted_annotation_objects_raw_scanned": scanned,
            "heldout_metadata_members_opened": False,
            "audio_or_video_media_read": False,
            "model_loaded": False,
            "quality_evaluation_performed": False,
            "sealed_audit_loaded": False,
            "audit_script_sha256": sha256_file(Path(__file__)),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
