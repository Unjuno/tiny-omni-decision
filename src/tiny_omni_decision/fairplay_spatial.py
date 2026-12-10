"""Data contract for a FAIR-Play left/right transform-parity Decision task.

The target is agreement between *applied transformations*, not a verified
absolute sound-source location. Keep transform metadata out of model inputs.
"""

from __future__ import annotations

from collections import Counter
from pathlib import PurePosixPath
from typing import Any

TASK_ID = "fairplay_lr_transform_parity_v1"
QUESTION = "Do the left-right audio and video transformations have the same parity?"
OPTIONS = ("different", "same")
ALLOWED_SPLITS = frozenset({"train", "validation"})


def target_for_transforms(*, audio_swapped: bool, video_reflected: bool) -> int:
    """Return the option index for transformation-parity agreement."""
    return int(bool(audio_swapped) == bool(video_reflected))


def build_quartet(clip_id: str, split: str) -> list[dict[str, Any]]:
    """Create four same-source, balanced examples without copying media."""
    if split not in ALLOWED_SPLITS:
        raise ValueError("only train and validation are allowed; test stays sealed")
    if not clip_id.isdigit():
        raise ValueError("clip_id must be the numeric source ID")

    group_id = f"fairplay:{clip_id}"
    audio_uri = str(PurePosixPath("audio") / f"{clip_id}.wav")
    video_uri = str(PurePosixPath("video") / f"{clip_id}.mp4")
    rows: list[dict[str, Any]] = []
    for audio_swapped in (False, True):
        for video_reflected in (False, True):
            target = target_for_transforms(
                audio_swapped=audio_swapped,
                video_reflected=video_reflected,
            )
            rows.append(
                {
                    "sample_id": (
                        f"{TASK_ID}:{clip_id}:a{int(audio_swapped)}:"
                        f"v{int(video_reflected)}"
                    ),
                    "group_id": group_id,
                    "split": split,
                    "task_id": TASK_ID,
                    "question": QUESTION,
                    "options": list(OPTIONS),
                    "target": target,
                    "inputs": {
                        "audio_uri": audio_uri,
                        "video_uri": video_uri,
                    },
                    "transform_provenance": {
                        "audio_channel_swap": audio_swapped,
                        "video_horizontal_reflection": video_reflected,
                        "target_rule": "1 iff transform bits are equal",
                    },
                }
            )
    return rows


def build_split_rows(clip_ids: list[str], split: str) -> list[dict[str, Any]]:
    """Expand an ordered, duplicate-free clip list into parity quartets."""
    if split not in ALLOWED_SPLITS:
        raise ValueError("only train and validation are allowed; test stays sealed")
    if not clip_ids:
        raise ValueError("clip_ids must not be empty")
    if len(clip_ids) != len(set(clip_ids)):
        raise ValueError("duplicate clip IDs are not allowed")
    return [row for clip_id in clip_ids for row in build_quartet(clip_id, split)]


def summarize_split_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate quartets and summarize exact input/class balance."""
    if not rows:
        raise ValueError("rows must not be empty")
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_group.setdefault(row["group_id"], []).append(row)

    audio_targets: dict[tuple[str, bool], set[int]] = {}
    video_targets: dict[tuple[str, bool], set[int]] = {}
    counts: Counter[int] = Counter()
    for group_rows in by_group.values():
        if len(group_rows) != 4:
            raise ValueError("every source clip must have exactly four transforms")
        transform_pairs = {
            (
                row["transform_provenance"]["audio_channel_swap"],
                row["transform_provenance"]["video_horizontal_reflection"],
            )
            for row in group_rows
        }
        if transform_pairs != {(False, False), (False, True), (True, False), (True, True)}:
            raise ValueError("quartet is missing a unique transform combination")
        if len({row["inputs"]["audio_uri"] for row in group_rows}) != 1:
            raise ValueError("audio source asset changed within a quartet")
        if len({row["inputs"]["video_uri"] for row in group_rows}) != 1:
            raise ValueError("video source asset changed within a quartet")
        if Counter(row["target"] for row in group_rows) != Counter({0: 2, 1: 2}):
            raise ValueError("each quartet must have two examples per target")
        for row in group_rows:
            provenance = row["transform_provenance"]
            audio_key = (row["inputs"]["audio_uri"], provenance["audio_channel_swap"])
            video_key = (row["inputs"]["video_uri"], provenance["video_horizontal_reflection"])
            audio_targets.setdefault(audio_key, set()).add(row["target"])
            video_targets.setdefault(video_key, set()).add(row["target"])
            counts[row["target"]] += 1

    if any(targets != {0, 1} for targets in audio_targets.values()):
        raise ValueError("audio-only inputs must pair with both target labels")
    if any(targets != {0, 1} for targets in video_targets.values()):
        raise ValueError("video-only inputs must pair with both target labels")

    return {
        "groups": len(by_group),
        "rows": len(rows),
        "unique_audio_assets": len({row["inputs"]["audio_uri"] for row in rows}),
        "unique_video_assets": len({row["inputs"]["video_uri"] for row in rows}),
        "class_counts": {str(label): counts[label] for label in (0, 1)},
        "each_unimodal_input_has_both_labels": True,
    }
