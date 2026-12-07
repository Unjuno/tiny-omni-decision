"""Extract a frozen VideoPrism/state/action cache from a pinned five-task split."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from scripts.extract_robocasa_frozen_videoprism_features import (
    VIDEO_CHECKPOINT_SHA256,
    VIDEO_FRAMES,
    VideoPrismWorker,
    _decode_selected_frames,
    sha256_file,
)

DATASET_REVISION = "522e4ffa3bb9d9729f79b241c65fc9e589f2659c"
CAMERA = "robot0_agentview_left"
CONTEXT_FRAMES = 20
FUTURE_FRAMES = 20
TASK_ORDER = (
    "ChooseRipeFruit",
    "GetToastedBread",
    "MultistepSteaming",
    "PortionOnSize",
    "SizeSorting",
)


def query_frames(length: int, *, count: int = 3) -> tuple[int, ...]:
    """Choose deterministic temporal queries with a past-only context and future target."""
    if length <= CONTEXT_FRAMES + FUTURE_FRAMES:
        raise ValueError("episode is too short for the fixed temporal horizon")
    first = CONTEXT_FRAMES
    last = length - FUTURE_FRAMES - 1
    values = np.rint(np.linspace(first, last, count)).astype(np.int64)
    queries = tuple(int(value) for value in values)
    if len(set(queries)) != count:
        raise ValueError("episode is too short for unique query positions")
    return queries


def _history_frames(query: int) -> tuple[int, ...]:
    return tuple(
        int(value)
        for value in np.rint(np.linspace(query - CONTEXT_FRAMES, query, VIDEO_FRAMES))
    )


def _array(table: Any, name: str, dimensions: int) -> np.ndarray:
    column = table[name].combine_chunks()
    return np.asarray(column.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(
        table.num_rows, dimensions
    )


def _video_member_index(
    members: list[tarfile.TarInfo],
) -> tuple[dict[int, tarfile.TarInfo], dict[int, tarfile.TarInfo]]:
    parquet: dict[int, tarfile.TarInfo] = {}
    video: dict[int, tarfile.TarInfo] = {}
    parquet_pattern = re.compile(r"episode_(\d+)\.parquet$")
    video_pattern = re.compile(
        rf"observation\.images\.{re.escape(CAMERA)}/episode_(\d+)\.mp4$"
    )
    for member in members:
        if not member.isfile():
            continue
        match = parquet_pattern.search(member.name)
        if match:
            parquet[int(match.group(1))] = member
        match = video_pattern.search(member.name)
        if match:
            video[int(match.group(1))] = member
    return parquet, video


def _episode_group(
    archive: tarfile.TarFile, members: dict[str, tarfile.TarInfo], episode: int
) -> str:
    metadata_member = members.get(
        f"lerobot/extras/episode_{episode:06d}/ep_meta.json",
        members.get(f"lerobot/extras/episode_{episode}/ep_meta.json"),
    )
    if metadata_member is None:
        raise ValueError(f"missing episode metadata for {episode}")
    stream = archive.extractfile(metadata_member)
    if stream is None:
        raise OSError(f"cannot read episode metadata for {episode}")
    metadata = json.load(stream)
    return f"{metadata['layout_id']}:{metadata['style_id']}"


def _extract_archive_split(
    *,
    task: str,
    task_index: int,
    archive_path: Path,
    expected_archive_sha256: str,
    selected_groups: set[str],
    split: str,
    worker: VideoPrismWorker,
    av: Any,
    max_episodes: int | None = None,
) -> dict[str, list[Any]]:
    import pyarrow.parquet as pq

    result: dict[str, list[Any]] = {
        key: []
        for key in (
            "video_features",
            "state_features",
            "future_states",
            "actions",
            "task_indices",
            "sample_ids",
            "group_ids",
            "episode_ids",
            "query_frames",
            "video_sha256",
        )
    }
    with tarfile.open(archive_path, "r:") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        member_map = {member.name: member for member in members}
        parquet_members, video_members = _video_member_index(members)
        selected_episode_count = 0
        for episode in sorted(parquet_members):
            group = _episode_group(archive, member_map, episode)
            if group not in selected_groups:
                continue
            if max_episodes is not None and selected_episode_count >= max_episodes:
                break
            selected_episode_count += 1
            if episode not in video_members:
                raise FileNotFoundError(f"{task} episode {episode} lacks {CAMERA}")
            parquet_stream = archive.extractfile(parquet_members[episode])
            video_stream = archive.extractfile(video_members[episode])
            if parquet_stream is None or video_stream is None:
                raise OSError(f"cannot read {task} episode {episode}")
            table = pq.read_table(
                io.BytesIO(parquet_stream.read()),
                columns=["observation.state", "action"],
            )
            states = _array(table, "observation.state", 16)
            actions = _array(table, "action", 12)
            if not np.isfinite(states).all() or not np.isfinite(actions).all():
                raise ValueError(f"non-finite state/action in {task} episode {episode}")
            queries = query_frames(table.num_rows)
            histories = [_history_frames(query) for query in queries]
            needed = {frame for history in histories for frame in history}
            video_bytes = video_stream.read()
            media_hash = hashlib.sha256(video_bytes).hexdigest()
            decoded = _decode_selected_frames(video_bytes, needed, av)
            frames = {frame: decoded[frame] for frame in needed}
            windows = np.stack(
                [np.stack([frames[index] for index in history]) for history in histories]
            )
            state_windows = np.stack(
                [states[np.asarray(history, dtype=np.int64)] for history in histories]
            )
            future_indices = np.asarray(queries, dtype=np.int64) + FUTURE_FRAMES
            for offset in range(0, len(windows), 8):
                worker_batch = windows[offset : offset + 8]
                valid = len(worker_batch)
                if valid < 8:
                    worker_batch = np.concatenate(
                        [worker_batch, np.repeat(worker_batch[-1:], 8 - valid, axis=0)]
                    )
                features = worker.encode(worker_batch)[:valid]
                result["video_features"].extend(features.astype(np.float32))
            result["state_features"].extend(state_windows.astype(np.float32))
            result["future_states"].extend(states[future_indices].astype(np.float32))
            result["actions"].extend(actions[future_indices].astype(np.float32))
            result["task_indices"].extend([task_index] * len(queries))
            result["sample_ids"].extend(
                [f"{task}/{group}/episode_{episode}/q_{query}" for query in queries]
            )
            result["group_ids"].extend([group] * len(queries))
            result["episode_ids"].extend([f"{task}/{episode}"] * len(queries))
            result["query_frames"].extend(queries)
            result["video_sha256"].extend([media_hash] * len(queries))
            print(
                json.dumps(
                    {
                        "event": "episode_complete",
                        "split": split,
                        "task": task,
                        "group": group,
                        "episode": episode,
                        "queries": list(queries),
                    }
                ),
                flush=True,
            )
    if sha256_file(archive_path) != expected_archive_sha256:
        raise ValueError(f"{task} archive changed during feature extraction")
    return result


def _merge(parts: list[dict[str, list[Any]]]) -> dict[str, np.ndarray]:
    keys = parts[0].keys()
    merged: dict[str, np.ndarray] = {}
    string_keys = {"sample_ids", "group_ids", "episode_ids", "video_sha256"}
    int_keys = {"task_indices", "query_frames"}
    for key in keys:
        dtype = str if key in string_keys else np.int64 if key in int_keys else np.float32
        merged[key] = np.asarray([item for part in parts for item in part[key]], dtype=dtype)
    if not len(merged["sample_ids"]):
        raise ValueError("frozen split produced no samples")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-audit", type=Path, required=True)
    parser.add_argument("--archive-receipt", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--worker-python", type=Path, required=True)
    parser.add_argument("--worker-script", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-episodes-per-task", type=int)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if args.max_episodes_per_task is not None and args.max_episodes_per_task < 1:
        raise ValueError("--max-episodes-per-task must be positive")
    checkpoint = args.checkpoint.resolve(strict=True)
    if sha256_file(checkpoint) != VIDEO_CHECKPOINT_SHA256:
        raise ValueError("VideoPrism checkpoint hash mismatch")
    audit = json.loads(args.split_audit.read_text(encoding="utf-8"))
    receipt_rows = json.loads(args.archive_receipt.read_text(encoding="utf-8"))
    receipt = {row["task"]: row for row in receipt_rows}
    if set(receipt) != set(TASK_ORDER) or audit.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("source task set or dataset revision differs from the frozen spec")
    split = audit["group_split"]
    train_groups = set(split["train_scene_groups"])
    validation_groups = set(split["validation_scene_groups"])
    if train_groups & validation_groups or not train_groups or not validation_groups:
        raise ValueError("frozen scene split is empty or overlapping")
    for row in receipt.values():
        if sha256_file(Path(row["local_path"])) != row["sha256"]:
            raise ValueError(f"archive hash mismatch: {row['task']}")
    worker_commit = subprocess.run(
        ["git", "-C", str(args.source_root.resolve(strict=True)), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if worker_commit != "c6eba0ece3dd49a24ffc44582966997a4a59f1d8":
        raise ValueError("VideoPrism source revision mismatch")
    import av
    import pyarrow

    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    worker = VideoPrismWorker(
        args.worker_python.resolve(strict=True),
        args.worker_script.resolve(strict=True),
        checkpoint,
        args.source_root.resolve(strict=True),
    )
    if worker.ready.get("checkpoint_sha256") != VIDEO_CHECKPOINT_SHA256:
        raise ValueError("worker loaded an unexpected VideoPrism checkpoint")
    all_data: dict[str, dict[str, np.ndarray]] = {}
    try:
        for split_name, groups in (("train", train_groups), ("validation", validation_groups)):
            parts = []
            for task_index, task in enumerate(TASK_ORDER):
                parts.append(
                    _extract_archive_split(
                        task=task,
                        task_index=task_index,
                        archive_path=Path(receipt[task]["local_path"]),
                        expected_archive_sha256=receipt[task]["sha256"],
                        selected_groups=groups,
                        split=split_name,
                        worker=worker,
                        av=av,
                        max_episodes=args.max_episodes_per_task,
                    )
                )
            all_data[split_name] = _merge(parts)
    finally:
        worker.close()
    train_groups_seen = set(all_data["train"]["group_ids"].tolist())
    validation_groups_seen = set(all_data["validation"]["group_ids"].tolist())
    if train_groups_seen & validation_groups_seen:
        raise ValueError("extracted train/validation scene identities overlap")
    train_media = set(all_data["train"]["video_sha256"].tolist())
    validation_media = set(all_data["validation"]["video_sha256"].tolist())
    if train_media & validation_media:
        raise ValueError("extracted train/validation media identities overlap")
    feature_path = output / "frozen-action-features.npz"
    np.savez_compressed(
        feature_path,
        **{
            f"{split}_{key}": value
            for split_name, data in all_data.items()
            for key, value in data.items()
            for split in [split_name]
        },
    )
    metadata = {
        "status": (
            "PASS_FROZEN_VIDEO_STATE_ACTION_FEATURE_SMOKE"
            if args.max_episodes_per_task is not None
            else "PASS_FROZEN_VIDEO_STATE_ACTION_FEATURE_EXTRACTION"
        ),
        "dataset_revision": DATASET_REVISION,
        "scene_split_sha256": sha256_file(args.split_audit),
        "archive_receipt_sha256": sha256_file(args.archive_receipt),
        "checkpoint_sha256": VIDEO_CHECKPOINT_SHA256,
        "video_source_commit": worker_commit,
        "video_parameters": int(worker.ready["parameter_count"]),
        "camera": CAMERA,
        "context_frames": CONTEXT_FRAMES,
        "horizon_frames": FUTURE_FRAMES,
        "queries_per_episode": 3,
        "max_episodes_per_task": args.max_episodes_per_task,
        "feature_shapes": {
            split: {
                key: list(value.shape)
                for key, value in data.items()
                if key in {"video_features", "state_features", "future_states", "actions"}
            }
            for split, data in all_data.items()
        },
        "sample_id_order_sha256": {
            split: hashlib.sha256(
                ("\n".join(data["sample_ids"].tolist()) + "\n").encode("utf-8")
            ).hexdigest()
            for split, data in all_data.items()
        },
        "unique_groups": {
            split: len(set(data["group_ids"].tolist())) for split, data in all_data.items()
        },
        "unique_media": {
            split: len(set(data["video_sha256"].tolist())) for split, data in all_data.items()
        },
        "unique_episodes": {
            split: len(set(data["episode_ids"].tolist())) for split, data in all_data.items()
        },
        "samples_by_task": {
            split: {
                task: int(np.count_nonzero(data["task_indices"] == index))
                for index, task in enumerate(TASK_ORDER)
            }
            for split, data in all_data.items()
        },
        "feature_file": str(feature_path),
        "feature_file_sha256": sha256_file(feature_path),
        "feature_file_bytes": feature_path.stat().st_size,
        "python": sys.version,
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "av": av.__version__,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "backend": worker.ready["backend"],
        "gpu_used": False,
        "sealed_or_target_split_read": False,
        "model_parameters_updated": False,
        "task_instruction_text_used": False,
    }
    (output / "run-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
