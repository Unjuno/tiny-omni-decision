"""Count TRAIN-only, cross-class simultaneous AVPS-360 source pairs.

This is a label-structure feasibility audit, not a model-quality evaluation.
The input annotation JSON also contains non-TRAIN records; those annotation
objects are raw-scanned and decoded only when mapped to the exact pinned
STARSS23 TRAIN allowlist.
"""

import argparse
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

from scripts.audit_avps360_train_annotations import (
    CLASS_NAMES,
    EXPECTED_ANNOTATION_SHA256,
    EXPECTED_TRAIN_SPLIT_SHA256,
    _raw_array_items,
    load_allowlist,
    sha256_file,
)


def audit_document(document: str, rows: list[dict]) -> dict:
    if not rows or any(row.get("split") != "train" for row in rows):
        raise ValueError("only an explicit TRAIN allowlist is accepted")
    allowed_clips = {row["clip"] for row in rows}
    room_by_clip = {row["clip"]: row["room"] for row in rows}
    video_by_clip = {}
    for raw in _raw_array_items(document, "videos"):
        video = json.loads(raw)
        clip = video.get("clip_stem")
        if clip in allowed_clips:
            if clip in video_by_clip:
                raise ValueError(f"duplicate video metadata for allowlisted clip {clip}")
            video_by_clip[clip] = video
    if set(video_by_clip) != allowed_clips:
        raise ValueError("allowlisted clips are missing video metadata")
    clip_by_video_id = {v["id"]: clip for clip, v in video_by_clip.items()}
    if len(clip_by_video_id) != len(video_by_clip):
        raise ValueError("video IDs are not unique across allowlisted recordings")

    # frame_sources[(clip, frame)] maps each class to the distinct annotated
    # track IDs whose person masks are visible at that frame.
    frame_sources = defaultdict(lambda: defaultdict(set))
    scanned_nontrain = 0
    track_number = 0
    for raw in _raw_array_items(document, "annotations"):
        # Read only the integer routing key before deciding whether to decode
        # the complete annotation object.
        match = re.search(r'"video_id"\s*:\s*(\d+)', raw)
        if match is None:
            raise ValueError("annotation item has no video_id")
        video_id = int(match.group(1))
        clip = clip_by_video_id.get(video_id)
        if clip is None:
            scanned_nontrain += 1
            continue
        annotation = json.loads(raw)
        if annotation.get("video_id") != video_id:
            raise ValueError("annotation routing key changed during decoding")
        labels = annotation.get("sound_event_classes")
        masks = annotation.get("segmentations")
        expected_frames = video_by_clip[clip]["length"]
        if not isinstance(labels, list) or not isinstance(masks, list):
            raise ValueError("track labels and masks must be arrays")
        if len(labels) != expected_frames or len(masks) != expected_frames:
            raise ValueError("track arrays do not match the video frame count")
        track_id = track_number
        track_number += 1
        for frame_index, frame_labels in enumerate(labels):
            if not isinstance(frame_labels, list):
                raise ValueError("per-frame sound-event labels must be arrays")
            if not frame_labels:
                continue
            if not isinstance(frame_labels, list) or any(
                c not in CLASS_NAMES for c in frame_labels
            ):
                raise ValueError("unknown or malformed sound-event class id")
            if masks[frame_index] is None:
                continue
            for class_id in set(frame_labels):
                frame_sources[(clip, frame_index)][class_id].add(track_id)

    pair_frames = defaultdict(set)
    pair_windows = defaultdict(set)
    pair_clips = defaultdict(set)
    pair_rooms = defaultdict(set)
    eligible_frames = set()
    eligible_windows = set()
    for (clip, frame_index), class_tracks in frame_sources.items():
        for left, right in itertools.combinations(sorted(class_tracks), 2):
            if not any(a != b for a in class_tracks[left] for b in class_tracks[right]):
                continue
            pair = (left, right)
            window = (clip, frame_index // 5)
            pair_frames[pair].add((clip, frame_index))
            pair_windows[pair].add(window)
            pair_clips[pair].add(clip)
            pair_rooms[pair].add(room_by_clip[clip])
            eligible_frames.add((clip, frame_index))
            eligible_windows.add(window)

    pairs = []
    for pair in sorted(pair_frames):
        pairs.append(
            {
                "classes": [CLASS_NAMES[pair[0]], CLASS_NAMES[pair[1]]],
                "coactive_frames": len(pair_frames[pair]),
                "five_second_windows": len(pair_windows[pair]),
                "recordings": len(pair_clips[pair]),
                "rooms": len(pair_rooms[pair]),
            }
        )
    return {
        "scope": "exact frozen STARSS23 TRAIN allowlist only",
        "allowlist_recordings": len(allowed_clips),
        "independent_room_groups": len({row["room"] for row in rows}),
        "nontrain_annotation_objects_decoded": 0,
        "nontrain_annotation_objects_raw_scanned": scanned_nontrain,
        "eligible_visible_cross_class_frames": len(eligible_frames),
        "eligible_visible_cross_class_five_second_windows": len(eligible_windows),
        "class_pairs": pairs,
        "window_definition": "floor(frame_index / 5), relative to first 1 Hz annotation frame",
        "media_read": False,
        "model_loaded": False,
        "quality_evaluation_performed": False,
        "sealed_audit_loaded": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256_file(args.annotations) != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("pinned AVPS-360 annotation file changed")
    if sha256_file(args.train_split) != EXPECTED_TRAIN_SPLIT_SHA256:
        raise ValueError("pinned STARSS23 training split changed")
    rows = load_allowlist(args.train_split)
    result = audit_document(args.annotations.read_text(encoding="utf-8"), rows)
    result["inputs_sha256"] = {
        "avps360_dev_annotations_v2": EXPECTED_ANNOTATION_SHA256,
        "starss23_train_allowlist": EXPECTED_TRAIN_SPLIT_SHA256,
    }
    result["audit_script_sha256"] = sha256_file(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
