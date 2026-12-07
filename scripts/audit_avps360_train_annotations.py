"""Audit AVPS-360 labels only for the pinned STARSS23 training allowlist.

The source JSON contains recordings outside this project's training split. Array
items are scanned as raw JSON and annotation objects are decoded only after
their video_id is mapped to an allowlisted training clip.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_ANNOTATION_SHA256 = (
    "d2e983115998e8258fe9697387f641bdb97beaec99853fd4babf942ea282c8d9"
)
EXPECTED_TRAIN_SPLIT_SHA256 = (
    "571c2b537a809b2f92c9289fd932c20e0169ca1c0e38f4dc0f4c6ad6ef2ac978"
)
CLASS_NAMES = {
    0: "female_speech",
    1: "male_speech",
    2: "clapping",
    4: "laughter",
    6: "footsteps",
}
VIDEO_ID_PATTERN = re.compile(r'"video_id"\s*:\s*(\d+)')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _raw_array_items(document: str, key: str):
    """Yield raw top-level object items without decoding object contents."""
    match = re.search(rf'"{re.escape(key)}"\s*:\s*\[', document)
    if match is None:
        raise ValueError(f"top-level array {key!r} is missing")
    index = match.end()
    length = len(document)
    while index < length:
        while index < length and (document[index].isspace() or document[index] == ","):
            index += 1
        if index >= length or document[index] == "]":
            return
        if document[index] != "{":
            raise ValueError(f"{key!r} array contains a non-object item")
        start = index
        stack = ["{"]
        in_string = False
        escaped = False
        index += 1
        while index < length and stack:
            char = document[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char in "{[":
                stack.append(char)
            elif char in "}]":
                expected = "{" if char == "}" else "["
                if stack[-1] != expected:
                    raise ValueError(f"malformed {key!r} array item")
                stack.pop()
            index += 1
        if stack or in_string:
            raise ValueError(f"truncated {key!r} array item")
        yield document[start:index]


def load_allowlist(split_path: Path) -> list[dict]:
    if sha256_file(split_path) != EXPECTED_TRAIN_SPLIT_SHA256:
        raise ValueError("pinned STARSS23 training split changed")
    rows = [json.loads(line) for line in split_path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 49 or any(row.get("split") != "train" for row in rows):
        raise ValueError("expected exactly 49 frozen training recordings")
    clips = [row.get("clip") for row in rows]
    if any(not clip for clip in clips) or len(set(clips)) != len(clips):
        raise ValueError("training allowlist has missing or duplicate clip identities")
    return rows


def audit_document(document: str, rows: list[dict]) -> dict:
    allowed_clips = {row["clip"] for row in rows}
    videos = {}
    for raw in _raw_array_items(document, "videos"):
        video = json.loads(raw)
        clip = video.get("clip_stem")
        if clip in allowed_clips:
            if clip in videos:
                raise ValueError(f"duplicate video metadata for allowlisted clip {clip}")
            videos[clip] = video
    if set(videos) != allowed_clips:
        missing = allowed_clips - set(videos)
        raise ValueError(f"allowlisted clips missing AVPS video metadata: {len(missing)}")

    video_id_to_clip = {video["id"]: clip for clip, video in videos.items()}
    tracks = []
    skipped_annotation_items = 0
    for raw in _raw_array_items(document, "annotations"):
        match = VIDEO_ID_PATTERN.search(raw)
        if match is None:
            raise ValueError("annotation item has no video_id; cannot safely scope it")
        video_id = int(match.group(1))
        if video_id not in video_id_to_clip:
            skipped_annotation_items += 1
            continue
        annotation = json.loads(raw)
        if annotation.get("video_id") != video_id:
            raise ValueError("annotation video_id changed while decoding")
        tracks.append(annotation)

    track_counts = Counter()
    class_frame_counts = Counter()
    class_single_source_frames = Counter()
    class_multi_source_frames = Counter()
    active_track_frames = 0
    visible_mask_frames = 0
    active_without_mask = 0
    frame_active_tracks = defaultdict(list)
    for track in tracks:
        clip = video_id_to_clip[track["video_id"]]
        track_counts[clip] += 1
        labels = track.get("sound_event_classes")
        masks = track.get("segmentations")
        if not isinstance(labels, list) or not isinstance(masks, list):
            raise ValueError("track labels and masks must be per-frame arrays")
        if len(labels) != len(masks):
            raise ValueError("sound labels and masks have different frame counts")
        if len(labels) != videos[clip]["length"]:
            raise ValueError("track frame count differs from video metadata")
        for frame_index, frame_labels in enumerate(labels):
            if not frame_labels:
                continue
            if not isinstance(frame_labels, list) or any(
                label not in CLASS_NAMES for label in frame_labels
            ):
                raise ValueError("unknown or malformed sound-event class id")
            active_track_frames += 1
            frame_active_tracks[(clip, frame_index)].append(set(frame_labels))
            for label in frame_labels:
                class_frame_counts[label] += 1
            if masks[frame_index] is None:
                active_without_mask += 1
            else:
                visible_mask_frames += 1

    for active_tracks in frame_active_tracks.values():
        all_classes = set().union(*active_tracks)
        for label in all_classes:
            source_count = sum(label in labels for labels in active_tracks)
            if source_count == 1:
                class_single_source_frames[label] += 1
            else:
                class_multi_source_frames[label] += 1

    lengths = [video["length"] for video in videos.values()]
    return {
        "scope": "49 exact frozen STARSS23 training recordings only",
        "allowlist_clip_count": len(allowed_clips),
        "matched_video_count": len(videos),
        "non_allowlisted_annotation_items_decoded": 0,
        "non_allowlisted_annotation_items_raw_scanned": skipped_annotation_items,
        "unique_video_count": len(videos),
        "video_frames_at_1hz": sum(lengths),
        "video_length_frames_min_median_max": [
            min(lengths), sorted(lengths)[len(lengths) // 2], max(lengths)
        ],
        "person_tracks": len(tracks),
        "recordings_with_multiple_tracks": sum(n > 1 for n in track_counts.values()),
        "active_track_frames": active_track_frames,
        "visible_mask_frames_for_active_tracks": visible_mask_frames,
        "active_label_frames_without_mask": active_without_mask,
        "active_frames_by_class": {
            CLASS_NAMES[key]: class_frame_counts[key] for key in sorted(CLASS_NAMES)
        },
        "frames_with_one_source_by_class": {
            CLASS_NAMES[key]: class_single_source_frames[key] for key in sorted(CLASS_NAMES)
        },
        "frames_with_multiple_sources_by_class": {
            CLASS_NAMES[key]: class_multi_source_frames[key] for key in sorted(CLASS_NAMES)
        },
        "mask_absence_means_silence": False,
        "mask_based_candidate_generation_allowed": False,
        "media_read": False,
        "model_loaded": False,
        "sealed_audit_loaded": False,
        "quality_evaluation_performed": False,
        "interpretation": (
            "Promising narrow audio-visual source-to-region supervision. Mask-positive-only "
            "annotations cannot define negative-person distractors; candidate locations must "
            "be fixed independently of masks, and audio/video-shuffle controls are required."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256_file(args.annotations) != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("pinned AVPS-360 v2.0 annotation file changed")
    rows = load_allowlist(args.train_split)
    document = args.annotations.read_text(encoding="utf-8")
    report = audit_document(document, rows)
    report["input_sha256"] = {
        "avps360_dev_annotations_v2": EXPECTED_ANNOTATION_SHA256,
        "starss23_train_allowlist": EXPECTED_TRAIN_SPLIT_SHA256,
    }
    report["audit_script_sha256"] = sha256_file(Path(__file__))
    report["annotation_source"] = "Zenodo record 23400590, version 2.0, MIT"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
