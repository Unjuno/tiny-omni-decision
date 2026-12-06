"""Extract frozen VideoPrism and proprioception windows from a pinned RoboCasa archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import re
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

VIDEO_MODEL_REVISION = "be719a406d563b66f0ac969e7c94bab8e997c81a"
VIDEO_SOURCE_COMMIT = "c6eba0ece3dd49a24ffc44582966997a4a59f1d8"
VIDEO_CHECKPOINT_SHA256 = "61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29"
DATA_SOURCE_COMMIT = "e1e5355827e76b937255d252d053017e9a225bbd"
DATA_ARCHIVE_SHA256 = "3cd50388e7f37a32806ac25d5b7bff1414033868db47d7bedadcfaf04edbe8f4"
CAMERA = "robot0_agentview_left"
FRAME_SIZE = 288
CONTEXT_FRAMES = 20
FUTURE_FRAMES = 20
VIDEO_FRAMES = 8
FEATURE_CHANNELS = 768


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_id_sha256(sample_ids: list[str]) -> str:
    return hashlib.sha256(("\n".join(sample_ids) + "\n").encode("utf-8")).hexdigest()


def history_frame_indices(query_frame: int, num_frames: int = VIDEO_FRAMES) -> tuple[int, ...]:
    """Return a deterministic history ending at the query; never use a future frame."""
    if query_frame < 0 or num_frames < 1:
        raise ValueError("query_frame must be nonnegative and num_frames positive")
    start = max(0, query_frame - CONTEXT_FRAMES)
    return tuple(int(value) for value in np.rint(np.linspace(start, query_frame, num_frames)))


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--worker-python", type=Path, required=True)
    parser.add_argument("--worker-script", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def _read_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("source_archive_sha256") != DATA_ARCHIVE_SHA256:
        raise ValueError("split manifest is not bound to the pinned RoboCasa archive")
    train_groups = set(manifest["train"]["group_episode_targets"])
    validation_groups = set(manifest["validation"]["group_episode_targets"])
    if train_groups & validation_groups:
        raise ValueError("layout/style group overlaps between train and validation")
    if manifest.get("cross_split_group_overlap"):
        raise ValueError("split manifest records cross-split group overlap")
    return manifest


def _episode_assignments(manifest: dict[str, Any]) -> dict[str, dict[str, str]]:
    assignments: dict[str, dict[str, str]] = {"train": {}, "validation": {}}
    for split in assignments:
        for group, episodes in manifest[split]["group_episode_targets"].items():
            for item in episodes:
                episode = str(int(item["episode_index"]))
                if episode in assignments[split]:
                    raise ValueError(f"episode {episode} is listed more than once in {split}")
                assignments[split][episode] = group
    if set(assignments["train"]) & set(assignments["validation"]):
        raise ValueError("episode identity overlaps between train and validation")
    return assignments


def _member_index(
    members: list[tarfile.TarInfo],
) -> tuple[dict[int, tarfile.TarInfo], dict[int, tarfile.TarInfo]]:
    parquet: dict[int, tarfile.TarInfo] = {}
    videos: dict[int, tarfile.TarInfo] = {}
    parquet_pattern = re.compile(r"episode_(\d+)\.parquet$")
    video_pattern = re.compile(rf"observation\.images\.{CAMERA}/episode_(\d+)\.mp4$")
    for member in members:
        if not member.isfile():
            continue
        match = parquet_pattern.search(member.name)
        if match:
            parquet[int(match.group(1))] = member
        match = video_pattern.search(member.name)
        if match:
            videos[int(match.group(1))] = member
    return parquet, videos


def _ordered_examples(
    episodes: dict[int, dict[str, Any]],
    assignments: dict[str, str],
    split: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group in sorted(set(assignments.values())):
        for episode in sorted(
            int(value) for value, assigned_group in assignments.items() if assigned_group == group
        ):
            episode_row = episodes[episode]
            length = int(episode_row["length"])
            task_texts = episode_row.get("tasks") or []
            if len(task_texts) != 1:
                raise ValueError(f"episode {episode} must have exactly one task description")
            for query_frame in range(0, max(0, length - FUTURE_FRAMES), FUTURE_FRAMES):
                rows.append(
                    {
                        "id": f"steam_microwave/episode_{episode}/frame_{query_frame}",
                        "split": split,
                        "group": group,
                        "episode": episode,
                        "query_frame": query_frame,
                        "history_frames": history_frame_indices(query_frame),
                        "future_frame": query_frame + FUTURE_FRAMES,
                        "episode_length": length,
                        "task_text": str(task_texts[0]),
                    }
                )
    return rows


def _decode_selected_frames(
    video_bytes: bytes, requested: set[int], av: Any
) -> dict[int, np.ndarray]:
    with av.open(io.BytesIO(video_bytes), format="mp4") as container:
        streams = [stream for stream in container.streams if stream.type == "video"]
        if not streams:
            raise ValueError("selected RoboCasa media has no video stream")
        selected: dict[int, np.ndarray] = {}
        last = max(requested)
        for index, frame in enumerate(container.decode(streams[0])):
            if index in requested:
                selected[index] = frame.to_ndarray(format="rgb24")
            if index > last:
                break
    if selected.keys() != requested:
        raise ValueError(
            f"video is missing requested frames: {sorted(requested - selected.keys())}"
        )
    return selected


def _read_exact(stream: Any, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = stream.read(size - len(chunks))
        if not chunk:
            raise EOFError(f"feature worker ended after {len(chunks)}/{size} response bytes")
        chunks.extend(chunk)
    return bytes(chunks)


class VideoPrismWorker:
    """Keep the JAX/TensorFlow runtime isolated from the PyArrow archive reader."""

    def __init__(self, python: Path, script: Path, checkpoint: Path, source_root: Path) -> None:
        import os

        environment = os.environ.copy()
        environment["JAX_PLATFORMS"] = "cpu"
        environment["CUDA_VISIBLE_DEVICES"] = ""
        self.process = subprocess.Popen(
            [
                str(python),
                str(script),
                "--checkpoint",
                str(checkpoint),
                "--source-root",
                str(source_root),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            env=environment,
        )
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("could not open VideoPrism worker pipes")
        self.stdin = self.process.stdin
        self.stdout = self.process.stdout
        ready_line = self.stdout.readline()
        if not ready_line:
            raise RuntimeError("VideoPrism worker exited before reporting readiness")
        self.ready = json.loads(ready_line)
        if self.ready.get("status") != "ready" or self.ready.get("backend") != "cpu":
            raise RuntimeError(f"VideoPrism worker failed CPU readiness: {self.ready}")

    def encode(self, windows: np.ndarray) -> np.ndarray:
        if windows.dtype != np.uint8 or windows.ndim != 5:
            raise ValueError("worker inputs must be uint8 [B,T,H,W,3]")
        header = {"command": "encode", "shape": list(windows.shape), "nbytes": windows.nbytes}
        self.stdin.write(json.dumps(header).encode("utf-8") + b"\n")
        self.stdin.write(windows.tobytes(order="C"))
        self.stdin.flush()
        response_line = self.stdout.readline()
        if not response_line:
            raise RuntimeError("VideoPrism worker ended without an encode response")
        response = json.loads(response_line)
        if response.get("status") != "ok":
            raise RuntimeError(f"VideoPrism worker returned an error: {response}")
        shape = tuple(int(value) for value in response["shape"])
        raw = _read_exact(self.stdout, int(response["nbytes"]))
        features = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if shape != (len(windows), VIDEO_FRAMES, FEATURE_CHANNELS):
            raise ValueError(f"unexpected worker feature shape: {shape}")
        if not np.isfinite(features).all():
            raise ValueError("VideoPrism worker returned non-finite features")
        return features

    def close(self) -> None:
        if self.process.poll() is not None:
            return
        self.stdin.write(b'{"command":"shutdown"}\n')
        self.stdin.flush()
        self.stdout.readline()
        self.process.wait(timeout=30)


def _extract_split(
    *,
    split: str,
    rows: list[dict[str, Any]],
    parquet_members: dict[int, tarfile.TarInfo],
    video_members: dict[int, tarfile.TarInfo],
    archive: tarfile.TarFile,
    worker: VideoPrismWorker,
    av: Any,
    batch_size: int,
) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    by_episode: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_episode[row["episode"]].append(row)
    feature_parts: list[np.ndarray] = []
    state_parts: list[np.ndarray] = []
    stage_targets: list[np.ndarray] = []
    gripper_targets: list[np.ndarray] = []
    sample_ids: list[str] = []
    group_ids: list[str] = []
    episode_ids: list[int] = []
    episode_lengths: list[int] = []
    query_frames: list[int] = []
    task_texts: list[str] = []
    video_hashes: list[str] = []
    started = time.perf_counter()

    for episode in dict.fromkeys(row["episode"] for row in rows):
        if episode not in parquet_members or episode not in video_members:
            raise FileNotFoundError(f"RoboCasa parquet/video missing for episode {episode}")
        table_bytes = archive.extractfile(parquet_members[episode])
        video_stream = archive.extractfile(video_members[episode])
        if table_bytes is None or video_stream is None:
            raise OSError(f"could not read train/validation archive members for episode {episode}")
        table = pq.read_table(
            io.BytesIO(table_bytes.read()),
            columns=["observation.state", "action", "annotation.human.subtask_name"],
        )
        state_array = np.asarray(
            table["observation.state"].combine_chunks().values.to_numpy(), dtype=np.float32
        ).reshape(-1, 16)
        action_array = np.asarray(
            table["action"].combine_chunks().values.to_numpy(), dtype=np.float32
        ).reshape(-1, 12)
        stage_array = np.asarray(table["annotation.human.subtask_name"].to_numpy(), dtype=np.int64)
        rows_for_episode = by_episode[episode]
        required_frames = {frame for row in rows_for_episode for frame in row["history_frames"]}
        video_bytes = video_stream.read()
        media_hash = sha256_bytes(video_bytes)
        decoded = _decode_selected_frames(video_bytes, required_frames, av)
        ordered_frames = sorted(required_frames)
        processed = np.stack([decoded[index] for index in ordered_frames])
        frame_to_array = {frame: processed[index] for index, frame in enumerate(ordered_frames)}
        windows = np.stack(
            [
                np.stack([frame_to_array[index] for index in row["history_frames"]])
                for row in rows_for_episode
            ]
        )
        states = np.stack(
            [
                np.stack([state_array[index] for index in row["history_frames"]])
                for row in rows_for_episode
            ]
        )
        targets = np.asarray(
            [stage_array[row["future_frame"]] for row in rows_for_episode], dtype=np.int64
        )
        gripper = np.asarray(
            [
                np.sign(action_array[row["query_frame"], 11])
                != np.sign(action_array[row["future_frame"], 11])
                for row in rows_for_episode
            ],
            dtype=np.int64,
        )
        for offset in range(0, len(rows_for_episode), batch_size):
            stop = min(offset + batch_size, len(rows_for_episode))
            batch = windows[offset:stop]
            pad = batch_size - len(batch)
            if pad:
                batch = np.concatenate([batch, np.repeat(batch[-1:], pad, axis=0)], axis=0)
            sequence = worker.encode(batch)
            feature_parts.append(sequence[: stop - offset].astype(np.float32))

        state_parts.append(states.astype(np.float32))
        stage_targets.append(targets)
        gripper_targets.append(gripper)
        for row in rows_for_episode:
            sample_ids.append(row["id"])
            group_ids.append(row["group"])
            episode_ids.append(episode)
            episode_lengths.append(row["episode_length"])
            query_frames.append(row["query_frame"])
            task_texts.append(row["task_text"])
            video_hashes.append(media_hash)
        print(
            json.dumps(
                {
                    "event": "episode_features_complete",
                    "split": split,
                    "episode": episode,
                    "windows": len(rows_for_episode),
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }
            ),
            flush=True,
        )

    return {
        "video_features": np.concatenate(feature_parts),
        "state_features": np.concatenate(state_parts),
        "stage_targets": np.concatenate(stage_targets),
        "gripper_change_targets": np.concatenate(gripper_targets),
        "sample_ids": np.asarray(sample_ids),
        "group_ids": np.asarray(group_ids),
        "episode_ids": np.asarray(episode_ids, dtype=np.int64),
        "episode_lengths": np.asarray(episode_lengths, dtype=np.int64),
        "query_frames": np.asarray(query_frames, dtype=np.int64),
        "task_texts": np.asarray(task_texts),
        "video_sha256": np.asarray(video_hashes),
    }


def main() -> None:
    args = _args()
    archive_path = args.archive.resolve(strict=True)
    manifest_path = args.split_manifest.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    source_root = args.source_root.resolve(strict=True)
    worker_python = args.worker_python.resolve(strict=True)
    worker_script = args.worker_script.resolve(strict=True)
    output = args.output_dir.resolve()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite feature output: {output}")
    if sha256_file(archive_path) != DATA_ARCHIVE_SHA256:
        raise ValueError("RoboCasa archive SHA-256 differs from the pinned value")
    if sha256_file(checkpoint) != VIDEO_CHECKPOINT_SHA256:
        raise ValueError("VideoPrism checkpoint SHA-256 differs from the pinned value")
    source_commit = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if source_commit != VIDEO_SOURCE_COMMIT:
        raise ValueError(f"unexpected VideoPrism source commit: {source_commit}")
    manifest = _read_manifest(manifest_path)
    assignments = _episode_assignments(manifest)

    import av
    import pyarrow

    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    worker = VideoPrismWorker(worker_python, worker_script, checkpoint, source_root)
    if worker.ready.get("checkpoint_sha256") != VIDEO_CHECKPOINT_SHA256:
        raise ValueError("VideoPrism worker loaded an unexpected checkpoint")
    parameter_count = int(worker.ready["parameter_count"])
    if parameter_count != 114_365_184:
        raise ValueError(f"unexpected VideoPrism parameter count: {parameter_count}")
    try:
        with tarfile.open(archive_path, "r:") as archive:
            members = [member for member in archive.getmembers() if member.isfile()]
            parquet_members, video_members = _member_index(members)
            episodes_member = next(
                member for member in members if member.name.endswith("meta/episodes.jsonl")
            )
            episodes = {
                int(row["episode_index"]): row
                for row in (
                    json.loads(line)
                    for line in archive.extractfile(episodes_member)
                    .read()
                    .decode("utf-8")
                    .splitlines()
                )
            }
            split_data: dict[str, dict[str, np.ndarray]] = {}
            expected_ids: dict[str, str] = {}
            for split in ("train", "validation"):
                rows = _ordered_examples(episodes, assignments[split], split)
                ids = [row["id"] for row in rows]
                expected_ids[split] = ordered_id_sha256(ids)
                if expected_ids[split] != manifest[split]["sample_ids_sha256"]:
                    raise ValueError(
                        f"{split} sample ID order differs from the frozen split manifest"
                    )
                split_data[split] = _extract_split(
                    split=split,
                    rows=rows,
                    parquet_members=parquet_members,
                    video_members=video_members,
                    archive=archive,
                    worker=worker,
                    av=av,
                    batch_size=args.batch_size,
                )
    finally:
        worker.close()

    train_media = set(split_data["train"]["video_sha256"].tolist())
    validation_media = set(split_data["validation"]["video_sha256"].tolist())
    if train_media & validation_media:
        raise ValueError("video media hashes overlap between train and validation")
    feature_path = output / "frozen-features.npz"
    np.savez_compressed(
        feature_path,
        **{
            f"{split}_{key}": value
            for split, data in split_data.items()
            for key, value in data.items()
        },
    )
    result = {
        "status": "PASS_FROZEN_VIDEO_AND_STATE_FEATURE_EXTRACTION",
        "source_commit": DATA_SOURCE_COMMIT,
        "archive_sha256": DATA_ARCHIVE_SHA256,
        "archive_bytes": archive_path.stat().st_size,
        "checkpoint_revision": VIDEO_MODEL_REVISION,
        "checkpoint_sha256": VIDEO_CHECKPOINT_SHA256,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "video_source_commit": source_commit,
        "video_parameters": parameter_count,
        "camera": CAMERA,
        "frame_count": VIDEO_FRAMES,
        "context_frames": CONTEXT_FRAMES,
        "future_frames": FUTURE_FRAMES,
        "frame_size": FRAME_SIZE,
        "feature_shapes": {
            split: {
                "video": list(data["video_features"].shape),
                "state": list(data["state_features"].shape),
                "stage_targets": list(data["stage_targets"].shape),
                "gripper_change_targets": list(data["gripper_change_targets"].shape),
            }
            for split, data in split_data.items()
        },
        "sample_id_order_sha256": expected_ids,
        "train_unique_groups": len(set(split_data["train"]["group_ids"].tolist())),
        "validation_unique_groups": len(set(split_data["validation"]["group_ids"].tolist())),
        "cross_split_group_overlap": sorted(
            set(split_data["train"]["group_ids"].tolist())
            & set(split_data["validation"]["group_ids"].tolist())
        ),
        "cross_split_video_sha256_overlap": sorted(train_media & validation_media),
        "feature_file": str(feature_path),
        "feature_file_sha256": sha256_file(feature_path),
        "feature_file_bytes": feature_path.stat().st_size,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "av": av.__version__,
        "backend": worker.ready["backend"],
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "sealed_or_target_split_read": False,
        "model_parameters_updated": False,
    }
    result_path = output / "run-metadata.json"
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
