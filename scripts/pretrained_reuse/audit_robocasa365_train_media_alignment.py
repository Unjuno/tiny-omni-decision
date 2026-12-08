"""Verify pinned RoboCasa TRAIN video/action alignment on one group-safe episode per task."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

DATASET_ID = "nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos"
DATASET_REVISION = "522e4ffa3bb9d9729f79b241c65fc9e589f2659c"
CAMERA = "observation.images.robot0_agentview_left"
EPISODE_RE = re.compile(
    r"^pretrain/(atomic|composite)/([^/]+)/([^/]+)/lerobot/extras/episode_(\d+)/ep_meta\.json$"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _attempt_dir(root: Path, manifest_path: str) -> Path:
    path = Path(manifest_path)
    return path if path.is_absolute() else root / path


def _read_verified_json(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    if expected_sha256 and sha256_file(path) != expected_sha256:
        raise ValueError(f"SHA-256 mismatch: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def select_train_examples(
    *, manifest: dict[str, Any], combined: dict[str, Any], inventory_root: Path, parquet_root: Path
) -> list[dict[str, Any]]:
    split = combined["split"]
    train_groups = set(split["train_groups"])
    validation_groups = set(split["validation_groups"])
    if (
        train_groups & validation_groups
        or len(train_groups) != 805
        or len(validation_groups) != 202
    ):
        raise ValueError("combined group split is inconsistent with the frozen inventory")

    selected: dict[str, dict[str, Any]] = {}
    for attempt in manifest["attempts"]:
        attempt_path = _attempt_dir(inventory_root, attempt["path_outside_repository"])
        group_rows = attempt_path / "group-rows.jsonl"
        if sha256_file(group_rows) != attempt["group_rows_sha256"]:
            raise ValueError(f"group rows hash mismatch: {group_rows}")
        for line in group_rows.open(encoding="utf-8"):
            row = json.loads(line)
            match = EPISODE_RE.match(row["source_path"])
            if not match:
                raise ValueError(f"unexpected episode identity path: {row['source_path']}")
            partition, task, version, episode = match.groups()
            if row["group_id"] not in train_groups:
                continue
            parquet_path = parquet_root / partition / task / f"episode_{int(episode):06d}.parquet"
            if not parquet_path.is_file():
                continue
            candidate = {
                "partition": partition,
                "task": task,
                "version": version,
                "episode_index": int(episode),
                "group_id": row["group_id"],
                "identity_metadata_sha256": row["metadata_sha256"],
                "source_path": row["source_path"],
                "parquet_path": str(parquet_path),
            }
            task_key = f"{partition}/{task}"
            current = selected.get(task_key)
            rank = hashlib.sha256(f"1700:{row['source_path']}".encode()).hexdigest()
            if current is None or rank < current["selection_hash"]:
                selected[task_key] = {**candidate, "selection_hash": rank}
    if not selected:
        raise ValueError("no selected TRAIN episode has a local audited Parquet file")
    expected_tasks = {
        f"{task['partition']}/{task['task']}" for task in combined["selection"]["tasks"]
    }
    if set(selected) != expected_tasks:
        missing = sorted(expected_tasks - set(selected))
        raise ValueError(f"missing local TRAIN episode for selected tasks: {missing}")
    return [selected[name] for name in sorted(selected)]


def _tree_files(session: requests.Session, base_path: str) -> dict[str, dict[str, Any]]:
    url = f"https://huggingface.co/api/datasets/{DATASET_ID}/tree/{DATASET_REVISION}/{base_path}"
    response = session.get(url, params={"recursive": "true", "expand": "false"}, timeout=60)
    response.raise_for_status()
    items = response.json()
    return {item["path"]: item for item in items if item.get("type") == "file"}


def _expected_file(files: dict[str, dict[str, Any]], path: str) -> tuple[int, str]:
    item = files.get(path)
    if item is None:
        raise ValueError(f"file absent from pinned Hub tree: {path}")
    lfs = item.get("lfs") or {}
    expected_hash = lfs.get("oid")
    size = int(item.get("size", -1))
    if not expected_hash or len(expected_hash) != 64 or size < 0:
        raise ValueError(f"missing pinned size or SHA-256: {path}")
    return size, expected_hash


def _download_verified(
    session: requests.Session,
    source_path: str,
    output_path: Path,
    expected_hash: str,
    expected_size: int,
) -> None:
    url = (
        f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/"
        f"{quote(source_path, safe='/')}?download=true"
    )
    temporary_path = output_path.with_suffix(output_path.suffix + ".part")
    for attempt in range(3):
        digest = hashlib.sha256()
        received = 0
        try:
            with session.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with temporary_path.open("wb") as output:
                    for block in response.iter_content(1024 * 1024):
                        if not block:
                            continue
                        received += len(block)
                        if received > expected_size:
                            raise ValueError(f"download exceeded pinned size: {source_path}")
                        digest.update(block)
                        output.write(block)
            if received != expected_size or digest.hexdigest() != expected_hash:
                raise ValueError(f"download verification failed: {source_path}")
            temporary_path.replace(output_path)
            return
        except requests.RequestException:
            temporary_path.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise RuntimeError(f"unreachable retry state for {source_path}")


def _decode_video(path: Path) -> tuple[list[float], float]:
    import av

    with av.open(str(path)) as container:
        streams = [stream for stream in container.streams if stream.type == "video"]
        if len(streams) != 1:
            raise ValueError(f"expected one video stream: {path}")
        stream = streams[0]
        times: list[float] = []
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"video frame lacks presentation timestamp: {path}")
            times.append(float(frame.pts * stream.time_base))
        if len(times) < 2:
            raise ValueError(f"video contains fewer than two frames: {path}")
        return times, float(stream.average_rate)


def _audit_pair(example: dict[str, Any], video_path: Path) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq

    table = pq.read_table(
        example["parquet_path"],
        columns=["timestamp", "frame_index", "action", "observation.state"],
    )
    timestamps = table["timestamp"].to_numpy(zero_copy_only=False).astype(float)
    frame_indices = table["frame_index"].to_numpy(zero_copy_only=False).astype(int)
    action_column = table["action"].combine_chunks()
    state_column = table["observation.state"].combine_chunks()
    actions = np.asarray(
        action_column.values.to_numpy(zero_copy_only=False), dtype=np.float64
    ).reshape(table.num_rows, action_column.type.list_size)
    states = np.asarray(
        state_column.values.to_numpy(zero_copy_only=False), dtype=np.float64
    ).reshape(table.num_rows, state_column.type.list_size)
    row_count = table.num_rows
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError(f"non-finite action or state targets: {example['source_path']}")
    if row_count < 2 or len(set(frame_indices.tolist())) != row_count:
        raise ValueError(f"invalid or duplicate Parquet frame indices: {example['source_path']}")
    if any(b <= a for a, b in zip(frame_indices, frame_indices[1:], strict=False)):
        raise ValueError(f"non-increasing Parquet frame indices: {example['source_path']}")
    if not all(math.isfinite(value) for value in timestamps):
        raise ValueError(f"non-finite Parquet timestamp: {example['source_path']}")
    if any(b <= a for a, b in zip(timestamps, timestamps[1:], strict=False)):
        raise ValueError(f"non-increasing Parquet timestamps: {example['source_path']}")
    video_pts, fps = _decode_video(video_path)
    frames = len(video_pts)
    intervals = [b - a for a, b in zip(timestamps, timestamps[1:], strict=False)]
    parquet_period = sum(intervals) / len(intervals)
    video_duration = video_pts[-1] - video_pts[0]
    parquet_duration = timestamps[-1] - timestamps[0]
    duration_delta = abs(video_duration - parquet_duration)
    max_timestamp_delta = max(
        abs((video_pts[index] - video_pts[0]) - (timestamps[index] - timestamps[0]))
        for index in range(row_count)
    )
    if frames != row_count:
        raise ValueError(f"video/Parquet frame count mismatch: {frames} != {row_count}")
    return {
        **{key: example[key] for key in ("task", "partition", "episode_index", "group_id")},
        "parquet_sha256": sha256_file(Path(example["parquet_path"])),
        "parquet_rows": row_count,
        "action_dimensions": int(actions.shape[1]),
        "state_dimensions": int(states.shape[1]),
        "action_values_all_finite": bool(np.isfinite(actions).all()),
        "state_values_all_finite": bool(np.isfinite(states).all()),
        "base_motion_active_frames": int(
            np.count_nonzero(np.abs(actions[:, :4]).sum(axis=1) > 1e-5)
        ),
        "control_mode_values": sorted(float(value) for value in np.unique(actions[:, 4])),
        "gripper_close_values": sorted(float(value) for value in np.unique(actions[:, 11])),
        "parquet_frame_index_first_last": [int(frame_indices[0]), int(frame_indices[-1])],
        "parquet_median_period_seconds": float(sorted(intervals)[len(intervals) // 2]),
        "parquet_mean_period_seconds": parquet_period,
        "video_path": str(video_path),
        "video_sha256": sha256_file(video_path),
        "video_size_bytes": video_path.stat().st_size,
        "video_frames": frames,
        "video_average_fps": fps,
        "video_first_last_pts_seconds": [video_pts[0], video_pts[-1]],
        "max_relative_frame_timestamp_delta_seconds": max_timestamp_delta,
        "absolute_duration_delta_seconds": duration_delta,
        "timestamps_within_100_microseconds": bool(max_timestamp_delta <= 1e-4),
    }


def _alignment_pass(result: dict[str, Any]) -> bool:
    return (
        result["video_frames"] == result["parquet_rows"]
        and result["timestamps_within_100_microseconds"]
    )


def run_audit(
    manifest_path: Path,
    inventory_root: Path,
    parquet_root: Path,
    output_dir: Path,
    reuse_media_dir: Path | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to reuse output directory: {output_dir}")
    manifest = _read_verified_json(manifest_path)
    combined_entry = manifest["combined_result"]
    combined_path = Path(combined_entry["path_outside_repository"])
    combined = _read_verified_json(combined_path, combined_entry["sha256"])
    examples = select_train_examples(
        manifest=manifest,
        combined=combined,
        inventory_root=inventory_root,
        parquet_root=parquet_root,
    )
    session = requests.Session()
    session.headers["User-Agent"] = "tiny-omni-decision-robo-data-audit/1.0"

    plan: list[dict[str, Any]] = []
    files_by_task: dict[str, dict[str, dict[str, Any]]] = {}
    total_bytes = 0
    for example in examples:
        base = f"pretrain/{example['partition']}/{example['task']}/{example['version']}"
        if example["task"] not in files_by_task:
            files_by_task[example["task"]] = _tree_files(session, base)
        episode = example["episode_index"]
        video_source = f"{base}/lerobot/videos/chunk-000/{CAMERA}/episode_{episode:06d}.mp4"
        parquet_source = f"{base}/lerobot/data/chunk-000/episode_{episode:06d}.parquet"
        video_size, video_hash = _expected_file(files_by_task[example["task"]], video_source)
        parquet_size, parquet_hash = _expected_file(files_by_task[example["task"]], parquet_source)
        local_parquet = Path(example["parquet_path"])
        if (
            local_parquet.stat().st_size != parquet_size
            or sha256_file(local_parquet) != parquet_hash
        ):
            raise ValueError(f"local TRAIN Parquet does not match pinned source: {local_parquet}")
        destination = (
            (reuse_media_dir / "media" / f"{example['task']}__episode_{episode:06d}.mp4")
            if reuse_media_dir
            else output_dir / "media" / f"{example['task']}__episode_{episode:06d}.mp4"
        )
        plan.append(
            {
                **example,
                "video_source_path": video_source,
                "video_expected_size": video_size,
                "video_expected_sha256": video_hash,
                "parquet_source_path": parquet_source,
                "parquet_expected_size": parquet_size,
                "parquet_expected_sha256": parquet_hash,
                "video_local_path": str(destination),
            }
        )
        total_bytes += video_size
    max_bytes = 200 * 1024 * 1024
    if total_bytes > max_bytes:
        raise ValueError(f"sample media exceeds the 200 MiB safety limit: {total_bytes}")

    output_dir.mkdir(parents=True)
    start = time.monotonic()
    results = []
    for item in plan:
        video_path = Path(item["video_local_path"])
        print(
            json.dumps(
                {"event": "sample_start", "task": item["task"], "episode": item["episode_index"]}
            ),
            flush=True,
        )
        try:
            if reuse_media_dir:
                if (
                    not video_path.is_file()
                    or video_path.stat().st_size != item["video_expected_size"]
                    or sha256_file(video_path) != item["video_expected_sha256"]
                ):
                    raise ValueError(f"reused media does not match pinned source: {video_path}")
            else:
                video_path.parent.mkdir(parents=True, exist_ok=True)
                _download_verified(
                    session,
                    item["video_source_path"],
                    video_path,
                    item["video_expected_sha256"],
                    item["video_expected_size"],
                )
            metrics = _audit_pair(item, video_path)
            result = {"status": "PASS" if _alignment_pass(metrics) else "FAIL", **metrics}
        except (OSError, ValueError, requests.RequestException) as error:
            result = {
                "status": "FAIL",
                "task": item["task"],
                "partition": item["partition"],
                "episode_index": item["episode_index"],
                "group_id": item["group_id"],
                "error": f"{type(error).__name__}: {error}",
            }
        results.append(result)
        print(
            json.dumps(
                {"event": "sample_complete", "task": item["task"], "status": result["status"]}
            ),
            flush=True,
        )
    report = {
        "status": "TRAIN_MEDIA_SAMPLE_ALIGNMENT_AUDIT",
        "source": {"repo_id": DATASET_ID, "revision": DATASET_REVISION, "camera": CAMERA},
        "scope": {
            "selected_tasks": len(results),
            "selection": "one deterministic internally group-split TRAIN example per selected task",
            "train_only": True,
            "validation_or_sealed_labels_read": False,
            "model_or_checkpoint_loaded": False,
            "model_fit_or_evaluation": False,
            "gpu_used": False,
        },
        "input_hashes": {
            "manifest_sha256": sha256_file(manifest_path),
            "combined_group_result_sha256": sha256_file(combined_path),
            "group_rows_sha256": [entry["group_rows_sha256"] for entry in manifest["attempts"]],
        },
        "reused_verified_media_from": str(reuse_media_dir) if reuse_media_dir else None,
        "selected_source_video_bytes": total_bytes,
        "downloaded_video_bytes": 0 if reuse_media_dir else total_bytes,
        "elapsed_seconds": time.monotonic() - start,
        "media_alignment_pass_count": sum(
            item["status"] == "PASS"
            and item["timestamps_within_100_microseconds"]
            and item["video_frames"] == item["parquet_rows"]
            for item in results
        ),
        "sample_failure_count": sum(item["status"] != "PASS" for item in results),
        "all_samples_passed": all(item["status"] == "PASS" for item in results),
        "results": results,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_sha256"] = sha256_file(report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inventory-root", type=Path, required=True)
    parser.add_argument("--parquet-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-media-dir", type=Path)
    args = parser.parse_args()
    result = run_audit(
        args.manifest,
        args.inventory_root,
        args.parquet_root,
        args.output_dir,
        args.reuse_media_dir,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
