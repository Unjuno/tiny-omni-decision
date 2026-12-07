"""Build a train-only, fixed-choice source-region corpus from AVPS-360."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.audit_avps360_train_annotations import (
    CLASS_NAMES,
    EXPECTED_ANNOTATION_SHA256,
    EXPECTED_TRAIN_SPLIT_SHA256,
    VIDEO_ID_PATTERN,
    _raw_array_items,
    load_allowlist,
    sha256_file,
)

ARTIFACT_ROOT = Path("C:/CodexArtifacts/pretrained-reuse-r2")
VIDEO_CACHE = ARTIFACT_ROOT / "starss23-spatial-corpus-features-01"
AUDIO_CACHE = ARTIFACT_ROOT / "starss23-foa-channel-corpus-features-01"
VIDEO_RESULT_SHA256 = "e090428ed8b3d1362013655e7702cd042c3f4a0d885ba6da877857b9ee296a08"
AUDIO_RESULT_SHA256 = "38bbd1a67e1df5c75fb9c70d53a15f2fd6d745642229541df3e94535ee10cfb7"
VIDEO_FEATURE_SHA256 = "257a11a297aa79f2c509b2ca7cda67e4583545da454dc88fdfa6ab4930c46748"
AUDIO_FEATURE_SHA256 = "0d6aee00ded4db333f0e38b1d7cbee28cc70171683a4f487563cd102a17f9729"
SECTOR_ORDER = [
    "front", "front_left", "left", "back_left",
    "back", "back_right", "right", "front_right",
]
SECTOR_PATCH_COLUMNS = [[7, 8], [5, 6], [3, 4], [1, 2], [15, 0], [13, 14], [11, 12], [9, 10]]
PATCH_COLUMN_TO_SECTOR = {
    patch_column: sector_id
    for sector_id, columns in enumerate(SECTOR_PATCH_COLUMNS)
    for patch_column in columns
}
FRAME_TICK_PATTERN = re.compile(r"frame(\d+)\.jpg$")
WINDOW_ID_PATTERN = re.compile(r"(?P<clip>.+):t(?P<start>\d{4})-(?P<end>\d{4})$")


def _polygon_area_x_centroid(polygon: list[float]) -> tuple[float, float] | None:
    if len(polygon) < 6 or len(polygon) % 2:
        return None
    points = list(zip(polygon[0::2], polygon[1::2], strict=True))
    cross = [
        x0 * y1 - x1 * y0
        for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1], strict=True)
    ]
    twice_area = sum(cross)
    if abs(twice_area) < 1e-8:
        return None
    x_centroid = sum(
        (x0 + x1) * edge
        for (x0, _), (x1, _), edge in zip(
            points, points[1:] + points[:1], cross, strict=True
        )
    ) / (3 * twice_area)
    return abs(twice_area) / 2, x_centroid


def mask_sector(segmentation: list[list[float]] | None, width: int) -> int | None:
    """Map polygon area centroid to the pinned VideoPrism horizontal sector."""
    if not segmentation or width <= 0:
        return None
    area = 0.0
    x_vector = 0.0
    y_vector = 0.0
    for polygon in segmentation:
        result = _polygon_area_x_centroid(polygon)
        if result is None:
            continue
        polygon_area, center_x = result
        angle = 2 * math.pi * (center_x % width) / width
        area += polygon_area
        x_vector += polygon_area * math.cos(angle)
        y_vector += polygon_area * math.sin(angle)
    if area <= 0 or math.hypot(x_vector, y_vector) / area < 1e-6:
        return None
    center_x = (math.atan2(y_vector, x_vector) % (2 * math.pi)) * width / (2 * math.pi)
    patch_column = int(center_x * 16 / width) % 16
    return PATCH_COLUMN_TO_SECTOR[patch_column]


def validate_feature_cache(result_path: Path, feature_path: Path, result_sha: str,
                           feature_sha: str) -> dict:
    if sha256_file(result_path) != result_sha:
        raise ValueError(f"feature-cache receipt changed: {result_path}")
    if sha256_file(feature_path) != feature_sha:
        raise ValueError(f"feature-cache payload changed: {feature_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("training") is not False:
        raise ValueError("expected frozen inference feature cache")
    windows = result.get("windows")
    if not isinstance(windows, list) or len(windows) != 2720:
        raise ValueError("unexpected feature-window inventory")
    array = np.load(feature_path, mmap_mode="r")
    if array.shape[0] != len(windows):
        raise ValueError("feature rows and pinned window inventory differ")
    return {"result": result, "windows": windows, "shape": list(array.shape)}


def _load_train_avps(annotations: Path, rows: list[dict]) -> tuple[dict, list[dict], int]:
    if sha256_file(annotations) != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("pinned AVPS-360 annotations changed")
    allowed = {row["clip"] for row in rows}
    document = annotations.read_text(encoding="utf-8")
    videos = {}
    for raw in _raw_array_items(document, "videos"):
        video = json.loads(raw)
        if video.get("clip_stem") in allowed:
            videos[video["clip_stem"]] = video
    if set(videos) != allowed:
        raise ValueError("AVPS video metadata differs from the frozen TRAIN allowlist")
    id_to_clip = {video["id"]: clip for clip, video in videos.items()}
    tracks = []
    nontrain_scanned = 0
    for raw in _raw_array_items(document, "annotations"):
        match = VIDEO_ID_PATTERN.search(raw)
        if match is None:
            raise ValueError("annotation lacks video_id; refusing unsafe filtering")
        if int(match.group(1)) not in id_to_clip:
            nontrain_scanned += 1
            continue
        track = json.loads(raw)
        tracks.append((id_to_clip[track["video_id"]], track))
    return videos, tracks, nontrain_scanned


def _window_inventory(windows: list[dict], allowed: set[str]) -> tuple[dict, dict]:
    selected_by_id = {}
    row_by_id = {}
    for index, window in enumerate(windows):
        match = WINDOW_ID_PATTERN.fullmatch(window["id"])
        if match is None:
            raise ValueError("unexpected feature-window identifier")
        clip = match.group("clip")
        if window.get("recording") != clip:
            raise ValueError("feature-window recording identity mismatch")
        if window.get("split") != "train":
            continue
        if clip not in allowed:
            continue
        if int(match.group("end")) - int(match.group("start")) != 5:
            raise ValueError("expected fixed five-second feature windows")
        selected_by_id[window["id"]] = window
        row_by_id[window["id"]] = index
    if len(selected_by_id) != 1955:
        raise ValueError("expected exactly 1,955 project TRAIN feature windows")
    if {window["recording"] for window in selected_by_id.values()} != allowed:
        raise ValueError("feature cache does not cover all and only TRAIN recordings")
    return selected_by_id, row_by_id


def build_examples(videos: dict, tracks: list[tuple[str, dict]],
                   windows_by_id: dict, feature_row_by_id: dict) -> tuple[list[dict], dict]:
    active = Counter()
    visible = Counter()
    target_counts = defaultdict(Counter)
    source_ids = defaultdict(lambda: defaultdict(set))
    unmapped_frames = Counter()
    unmapped_class_counts = Counter()

    for clip, track in tracks:
        video = videos[clip]
        labels = track["sound_event_classes"]
        masks = track["segmentations"]
        file_names = video["file_names"]
        if len(labels) != len(masks) or len(labels) != len(file_names):
            raise ValueError("AVPS frame arrays are not aligned")
        for frame_name, classes, segmentation in zip(file_names, labels, masks, strict=True):
            if not classes:
                continue
            match = FRAME_TICK_PATTERN.search(frame_name)
            if match is None:
                raise ValueError("unexpected AVPS frame filename")
            tick = int(match.group(1))
            start_seconds = (tick // 50) * 5
            window_id = f"{clip}:t{start_seconds:04d}-{start_seconds + 5:04d}"
            if window_id not in windows_by_id:
                unmapped_frames[clip] += len(classes)
                unmapped_class_counts.update(classes)
                continue
            sector = mask_sector(segmentation, video["width"])
            for class_id in classes:
                key = (window_id, class_id)
                active[key] += 1
                source_ids[key[0]][class_id].add(track["source_idx"])
                if sector is None:
                    continue
                visible[key] += 1
                target_counts[key][sector] += 1

    examples = []
    for (window_id, class_id), sector_counts in sorted(target_counts.items()):
        if class_id not in CLASS_NAMES:
            raise ValueError("unknown sound class in train labels")
        window = windows_by_id[window_id]
        total_visible = sum(sector_counts.values())
        active_count = active[(window_id, class_id)]
        visible_count = visible[(window_id, class_id)]
        target = [sector_counts.get(sector, 0) / total_visible for sector in range(8)]
        examples.append(
            {
                "id": f"{window_id}:class{class_id}",
                "window_id": window_id,
                "feature_row": feature_row_by_id[window_id],
                "recording": window["recording"],
                "room": window["room"],
                "media_sha256": window["media_sha256"],
                "class_id": class_id,
                "source_split": "train",
                "question": (
                    f"Which sector contains a visible person producing "
                    f"{CLASS_NAMES[class_id]}?"
                ),
                "option_ids": list(SECTOR_ORDER),
                "target_probabilities": target,
                "active_track_class_frames": active_count,
                "visible_target_frames": visible_count,
                "unlocalized_active_frames": active_count - visible_count,
                "source_track_count": len(source_ids[window_id][class_id]),
            }
        )
    summary = {
        "windows_with_active_class_labels": len(active),
        "windows_with_visible_targets": len(target_counts),
        "unmapped_active_class_frames": sum(unmapped_frames.values()),
        "unmapped_active_class_frames_by_recording": dict(sorted(unmapped_frames.items())),
        "unmapped_active_frames_by_class": {
            CLASS_NAMES[class_id]: unmapped_class_counts[class_id]
            for class_id in sorted(CLASS_NAMES)
        },
        "active_track_class_frames": sum(active.values()),
        "visible_target_track_class_frames": sum(visible.values()),
        "unlocalized_active_track_class_frames": sum(active.values()) - sum(visible.values()),
        "active_frames_by_class": {
            CLASS_NAMES[class_id]: sum(count for (window_id, cid), count in active.items()
                                       if cid == class_id)
            for class_id in sorted(CLASS_NAMES)
        },
        "visible_frames_by_class": {
            CLASS_NAMES[class_id]: sum(count for (window_id, cid), count in visible.items()
                                       if cid == class_id)
            for class_id in sorted(CLASS_NAMES)
        },
        "examples_by_class": {
            CLASS_NAMES[class_id]: sum(example["id"].endswith(f":class{class_id}")
                                       for example in examples)
            for class_id in sorted(CLASS_NAMES)
        },
        "examples_by_room": dict(sorted(Counter(example["room"] for example in examples).items())),
        "examples_with_multiple_target_sectors": sum(
            sum(probability > 0 for probability in example["target_probabilities"]) > 1
            for example in examples
        ),
        "example_count": len(examples),
    }
    return examples, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = load_allowlist(args.train_split)
    allowed = {row["clip"] for row in rows}
    video_cache = validate_feature_cache(
        VIDEO_CACHE / "result.json", VIDEO_CACHE / "features.npy",
        VIDEO_RESULT_SHA256, VIDEO_FEATURE_SHA256,
    )
    audio_cache = validate_feature_cache(
        AUDIO_CACHE / "result.json", AUDIO_CACHE / "features.npy",
        AUDIO_RESULT_SHA256, AUDIO_FEATURE_SHA256,
    )
    video_windows = video_cache["windows"]
    audio_windows = audio_cache["windows"]
    if [row["id"] for row in video_windows] != [row["id"] for row in audio_windows]:
        raise ValueError("audio/video feature-window order differs")
    if [row["split"] for row in video_windows] != [row["split"] for row in audio_windows]:
        raise ValueError("audio/video feature-window split differs")
    windows_by_id, feature_row_by_id = _window_inventory(video_windows, allowed)
    videos, tracks, nontrain_scanned = _load_train_avps(args.annotations, rows)
    examples, summary = build_examples(videos, tracks, windows_by_id, feature_row_by_id)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    examples_path = args.output_dir / "examples.jsonl"
    with examples_path.open("w", encoding="utf-8", newline="\n") as file:
        for example in examples:
            file.write(json.dumps(example, sort_keys=True) + "\n")
    report = {
        "scope": "AVPS-360 and frozen STARSS23 TRAIN recordings only",
        "question_contract": (
            "Five-second audio/video window plus sound-class query; select one "
            "of eight fixed azimuth sectors."
        ),
        "target_contract": (
            "Soft distribution of visible active-person mask area-centroid "
            "sectors across 1 Hz annotated frames in the window."
        ),
        "option_order": SECTOR_ORDER,
        "candidate_options_fixed_independently_of_labels": True,
        "train_recordings": len(allowed),
        "train_rooms": sorted({row["room"] for row in rows}),
        "train_windows": len(windows_by_id),
        "video_feature_shape": video_cache["shape"],
        "audio_feature_shape": audio_cache["shape"],
        "video_encoder_parameters": video_cache["result"]["parameters"],
        "audio_encoder_parameters": audio_cache["result"]["parameters"],
        "video_feature_sha256": VIDEO_FEATURE_SHA256,
        "audio_feature_sha256": AUDIO_FEATURE_SHA256,
        "avps_sha256": EXPECTED_ANNOTATION_SHA256,
        "train_allowlist_sha256": EXPECTED_TRAIN_SPLIT_SHA256,
        "nonallowlisted_annotation_objects_decoded": 0,
        "nonallowlisted_annotation_objects_raw_scanned": nontrain_scanned,
        "heldout_media_or_labels_loaded": False,
        "sealed_audit_loaded": False,
        "media_decoded": False,
        "model_loaded_or_trained": False,
        "summary": summary,
        "examples_sha256": hashlib.sha256(examples_path.read_bytes()).hexdigest(),
        "audit_script_sha256": sha256_file(Path(__file__)),
    }
    result_path = args.output_dir / "result.json"
    result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
