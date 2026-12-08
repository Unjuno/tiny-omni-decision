"""Decode one pinned TRAIN episode per RoboCasa task and check sensor sync."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_robocasa365_pretrain_groups import (
    REPO_ID,
    REVISION,
    sha256_bytes,
)

MAX_FILE_BYTES = 20_000_000
MAX_TOTAL_BYTES = 500_000_000
SEED = 17


def choose_one_episode_per_task(
    rows: list[dict[str, Any]], train_groups: set[str]
) -> list[dict[str, Any]]:
    by_task_group: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        source = row.get("source_path", "")
        parts = source.split("/")
        task = row.get("task")
        episode_index = row.get("episode_index")
        group_id = row.get("group_id")
        if (
            not source.startswith("pretrain/")
            or "/lerobot/extras/episode_" not in source
            or len(parts) < 8
            or parts[2] != task
            or parts[1] not in {"atomic", "composite"}
            or not isinstance(episode_index, int)
            or episode_index < 0
            or not isinstance(group_id, str)
        ):
            raise ValueError("invalid PRETRAIN TRAIN episode identity")
        if group_id in train_groups:
            by_task_group[f"{parts[1]}/{task}"][group_id].append(row)
    if len(by_task_group) != 40:
        raise ValueError("expected the frozen 40-task cohort")

    candidates: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for task, groups in by_task_group.items():
        choices = []
        for group_id, group_rows in groups.items():
            row = min(
                group_rows,
                key=lambda item: hashlib.sha256(
                    f"{SEED}:{task}:{group_id}:{item['episode_index']}".encode()
                ).hexdigest(),
            )
            choices.append((group_id, row))
        candidates[task] = sorted(
            choices,
            key=lambda item: hashlib.sha256(
                f"{SEED}:{task}:{item[0]}".encode()
            ).hexdigest(),
        )

    # Match one unique frozen group to each task where possible. This avoids
    # counting a reused layout/style group twice in the bounded QC sample.
    group_owner: dict[str, str] = {}
    assigned: dict[str, tuple[str, dict[str, Any]]] = {}

    def assign(task: str, visited: set[str]) -> bool:
        for group_id, row in candidates[task]:
            if group_id in visited:
                continue
            visited.add(group_id)
            previous = group_owner.get(group_id)
            if previous is None or assign(previous, visited):
                group_owner[group_id] = task
                assigned[task] = (group_id, row)
                return True
        return False

    task_order = sorted(candidates, key=lambda task: (len(candidates[task]), task))
    for task in task_order:
        if not assign(task, set()):
            raise ValueError("cannot select one distinct TRAIN group for each task")
    return [assigned[task][1] for task in sorted(assigned)]


def compare_frame_timing(
    parquet_timestamps: list[float], video_timestamps: list[float], *, fps: float
) -> dict[str, Any]:
    timestamp_count_match = len(parquet_timestamps) == len(video_timestamps)
    if not parquet_timestamps or not video_timestamps or fps <= 0:
        return {
            "timestamp_count_match": timestamp_count_match,
            "frame_count_delta": len(video_timestamps) - len(parquet_timestamps),
            "video_sensor_start_offset_seconds": None,
            "timestamp_max_abs_delta_seconds": None,
            "within_one_frame_tolerance": False,
        }
    paired = min(len(parquet_timestamps), len(video_timestamps))
    start_offset = float(video_timestamps[0]) - float(parquet_timestamps[0])
    deltas = [
        abs(
            (float(parquet_timestamps[i]) - float(parquet_timestamps[0]))
            - (float(video_timestamps[i]) - float(video_timestamps[0]))
        )
        for i in range(paired)
    ]
    maximum = max(deltas)
    return {
        "timestamp_count_match": timestamp_count_match,
        "frame_count_delta": len(video_timestamps) - len(parquet_timestamps),
        "video_sensor_start_offset_seconds": start_offset,
        "timestamp_max_abs_delta_seconds": maximum,
        "within_one_frame_tolerance": maximum <= (1.0 / fps),
    }


def _download_verified(receipt: dict[str, Any], destination: Path) -> int:
    url = (
        f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/"
        f"{urllib.parse.quote(receipt['path'], safe='/')}?download=true"
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-omni-train-video-sample-qc/1"}
    )
    digest = hashlib.sha256()
    count = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".partial")
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temp_path.open("wb") as out:
            while block := response.read(1024 * 1024):
                count += len(block)
                if count > MAX_FILE_BYTES or count > receipt["size_bytes"]:
                    raise ValueError(f"download exceeded pinned size: {receipt['path']}")
                digest.update(block)
                out.write(block)
        if count != receipt["size_bytes"]:
            raise ValueError(f"download size differs from pinned metadata: {receipt['path']}")
        if digest.hexdigest() != receipt["lfs_sha256"]:
            raise ValueError(f"download SHA-256 differs from pinned metadata: {receipt['path']}")
        temp_path.replace(destination)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return count


def _decode_video(path: Path) -> dict[str, Any]:
    import av

    frame_times: list[float] = []
    decoded_frames = 0
    with av.open(str(path)) as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError(f"expected one video stream in {path}")
        stream = streams[0]
        fps = float(stream.average_rate or stream.base_rate or 0)
        if not fps:
            raise ValueError(f"video stream has no usable frame rate: {path}")
        for frame in container.decode(stream):
            decoded_frames += 1
            if frame.pts is not None and frame.time_base is not None:
                frame_times.append(float(frame.pts * frame.time_base))
        return {
            "decoded_frames": decoded_frames,
            "fps": fps,
            "video_stream_count": len(streams),
            "audio_stream_count": len(container.streams.audio),
            "decoded_pts_count": len(frame_times),
            "decoded_timestamps_seconds": frame_times,
        }


def run_qc(
    *,
    group_result_path: Path,
    group_rows_paths: list[Path],
    video_identity_result_path: Path,
    parquet_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing attempt: {output_dir}")
    group_result = json.loads(group_result_path.read_text(encoding="utf-8"))
    video_result = json.loads(video_identity_result_path.read_text(encoding="utf-8"))
    if group_result.get("source", {}).get("revision") != REVISION:
        raise ValueError("group inventory revision mismatch")
    if video_result.get("source", {}).get("revision") != REVISION:
        raise ValueError("video identity audit revision mismatch")
    if video_result.get("scope", {}).get("missing_expected_video_files"):
        raise ValueError("video identity audit has missing selected files")
    split = group_result["split"]
    rows = [
        json.loads(line)
        for path in group_rows_paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    sampled_rows = choose_one_episode_per_task(rows, set(split["train_groups"]))
    if {row["group_id"] for row in sampled_rows} & set(split["validation_groups"]):
        raise ValueError("sampled TRAIN group overlaps frozen validation")

    sampled_keys = {
        (row["source_path"].split("/")[1], row["task"], row["episode_index"])
        for row in sampled_rows
    }
    receipts = [
        item
        for item in video_result["video_file_receipts"]
        if item["split"] == "train"
        and (item["partition"], item["task"], item["episode_index"]) in sampled_keys
    ]
    expected = sum(
        len(task["video_features"]) for task in video_result["per_task"].values()
    )
    if len(receipts) != expected or expected != 120:
        raise ValueError("expected three pinned video streams for each of 40 tasks")
    expected_bytes = sum(int(item["size_bytes"]) for item in receipts)
    if expected_bytes > MAX_TOTAL_BYTES:
        raise ValueError("bounded media sample exceeds the 500 MB budget")

    output_dir.mkdir(parents=True)
    media_root = output_dir / "train-video"
    results: list[dict[str, Any]] = []
    for receipt in sorted(
        receipts,
        key=lambda item: (item["partition"], item["task"], item["episode_index"], item["feature"]),
    ):
        relative = Path(receipt["partition"]) / receipt["task"] / receipt["feature"] / Path(
            receipt["path"]
        ).name
        destination = media_root / relative
        size = _download_verified(receipt, destination)
        decoded = _decode_video(destination)
        row = next(
            item
            for item in sampled_rows
            if item["source_path"].split("/")[1] == receipt["partition"]
            and item["task"] == receipt["task"]
            and item["episode_index"] == receipt["episode_index"]
        )
        parquet_path = (
            parquet_root
            / receipt["partition"]
            / receipt["task"]
            / f"episode_{receipt['episode_index']:06d}.parquet"
        )
        if not parquet_path.is_file():
            raise FileNotFoundError(f"pinned TRAIN Parquet absent locally: {parquet_path}")
        import pyarrow.parquet as pq

        table = pq.read_table(parquet_path, columns=["episode_index", "timestamp", "frame_index"])
        episode_ids = set(table["episode_index"].to_pylist())
        if episode_ids != {receipt["episode_index"]}:
            raise ValueError("TRAIN Parquet episode identity mismatch")
        sensor_times = [float(x) for x in table["timestamp"].to_pylist()]
        frame_indices = [int(x) for x in table["frame_index"].to_pylist()]
        timing = compare_frame_timing(
            sensor_times, decoded["decoded_timestamps_seconds"], fps=decoded["fps"]
        )
        timing["decoded_frame_count_match"] = (
            decoded["decoded_frames"] == table.num_rows
        )
        timing["video_frames_without_pts"] = (
            decoded["decoded_frames"] - decoded["decoded_pts_count"]
        )
        results.append(
            {
                "split": "train",
                "partition": receipt["partition"],
                "task": receipt["task"],
                "group_id": row["group_id"],
                "episode_index": receipt["episode_index"],
                "feature": receipt["feature"],
                "path": receipt["path"],
                "pinned_lfs_sha256": receipt["lfs_sha256"],
                "downloaded_bytes": size,
                "decoded_frames": decoded["decoded_frames"],
                "fps": decoded["fps"],
                "audio_stream_count": decoded["audio_stream_count"],
                "parquet_action_rows": table.num_rows,
                "parquet_frame_index_strictly_increasing": all(
                    b > a
                    for a, b in zip(frame_indices, frame_indices[1:], strict=False)
                ),
                "timing": timing,
            }
        )
    result = {
        "status": "TRAIN_ONLY_VIDEO_DECODE_AND_SENSOR_SYNC_SAMPLE_QC_NOT_MODEL_QUALITY",
        "source": {"repo_id": REPO_ID, "revision": REVISION},
        "inputs": {
            "group_result_sha256": sha256_bytes(group_result_path.read_bytes()),
            "group_rows_sha256": [sha256_bytes(path.read_bytes()) for path in group_rows_paths],
            "video_identity_result_sha256": sha256_bytes(
                video_identity_result_path.read_bytes()
            ),
        },
        "sampling": {
            "seed": SEED,
            "selection_rule": (
                "one episode from one unique frozen TRAIN group per task; "
                "SHA-256 ordered by seed/task/group/episode"
            ),
            "tasks": len(sampled_rows),
            "episodes": len(sampled_rows),
            "unique_groups": len({row["group_id"] for row in sampled_rows}),
            "validation_or_audit_payloads_read": False,
            "train_only": True,
        },
        "scope": {
            "video_files": len(results),
            "video_bytes": sum(item["downloaded_bytes"] for item in results),
            "all_files_hash_verified": all(
                item["pinned_lfs_sha256"] for item in results
            ),
            "media_decoded_on_cpu": True,
            "audio_tracks_found": sum(item["audio_stream_count"] > 0 for item in results),
            "model_fit_or_evaluation": False,
            "gpu_used": False,
        },
        "per_video": results,
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-result", type=Path, required=True)
    parser.add_argument("--group-rows", type=Path, nargs=2, required=True)
    parser.add_argument("--video-identity-result", type=Path, required=True)
    parser.add_argument("--parquet-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_qc(
        group_result_path=args.group_result,
        group_rows_paths=args.group_rows,
        video_identity_result_path=args.video_identity_result,
        parquet_root=args.parquet_root,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "episodes": result["sampling"]["episodes"],
                "unique_groups": result["sampling"]["unique_groups"],
                "video_files": result["scope"]["video_files"],
                "bytes": result["scope"]["video_bytes"],
                "all_hash_verified": result["scope"]["all_files_hash_verified"],
                "gpu_used": result["scope"]["gpu_used"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
