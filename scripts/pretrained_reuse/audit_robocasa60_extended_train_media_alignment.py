"""Check pinned video/Parquet frame alignment on one frozen TRAIN episode per added task."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import requests

from scripts.pretrained_reuse.audit_robocasa365_extended_train_targets import (
    COMBINED_SPLIT_SHA256,
    EXTENSION_RESULT_SHA256,
    EXTENSION_ROWS_SHA256,
    select_extended_train_rows,
    validate_source_file_manifest,
)
from scripts.pretrained_reuse.audit_robocasa365_pretrain_groups import (
    REPO_ID,
    REVISION,
    sha256_bytes,
)
from scripts.pretrained_reuse.audit_robocasa365_train_media_alignment import (
    CAMERA,
    _alignment_pass,
    _audit_pair,
    _download_verified,
    _expected_file,
    _tree_files,
    sha256_file,
)
from scripts.pretrained_reuse.audit_robocasa_multitask_train_action_support import (
    parquet_source_path,
)

SOURCE_FILES_SHA256 = "e207882e6fef1d0d474c64e97fc74913ce075f8f06a039aed8fd5f8f04a60027"
MAX_SAMPLE_MEDIA_BYTES = 200 * 1024 * 1024


def select_one_train_episode_per_task(
    selected_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_task: dict[str, dict[str, Any]] = {}
    for row in selected_rows:
        partition = row["source_path"].split("/")[1]
        if partition not in {"atomic", "composite"}:
            raise ValueError("selected episode is outside an expected PRETRAIN partition")
        row = {**row, "partition": partition}
        key = f"{partition}/{row['task']}"
        rank_input = f"17:robocasa60-media-alignment:{row['source_path']}"
        rank = hashlib.sha256(rank_input.encode()).hexdigest()
        current = by_task.get(key)
        if current is None or rank < current["selection_sha256"]:
            by_task[key] = {**row, "selection_sha256": rank}
    if len(by_task) != 20:
        raise ValueError(f"expected exactly 20 added TRAIN tasks, got {len(by_task)}")
    return [by_task[key] for key in sorted(by_task)]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_plan(
    *,
    group_result_path: Path,
    group_rows_path: Path,
    combined_split_path: Path,
    source_files_path: Path,
    parquet_root: Path,
) -> dict[str, Any]:
    if sha256_file(group_result_path) != EXTENSION_RESULT_SHA256:
        raise ValueError("frozen 20-task group result hash mismatch")
    if sha256_file(group_rows_path) != EXTENSION_ROWS_SHA256:
        raise ValueError("frozen 60-task group rows hash mismatch")
    if sha256_file(combined_split_path) != COMBINED_SPLIT_SHA256:
        raise ValueError("frozen 60-task split hash mismatch")
    group_result = _load_json(group_result_path)
    group_rows = [
        json.loads(line)
        for line in group_rows_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    split = _load_json(combined_split_path)
    selected = select_extended_train_rows(group_result, group_rows, split)
    source_files_bytes = source_files_path.read_bytes()
    if sha256_bytes(source_files_bytes) != SOURCE_FILES_SHA256:
        raise ValueError("pinned source-file manifest hash mismatch")
    source_files = json.loads(source_files_bytes)
    parquet_receipts = validate_source_file_manifest(source_files, selected)
    sample = select_one_train_episode_per_task(selected)

    plan_rows = []
    for row in sample:
        parquet_remote = parquet_source_path(row)
        local_name = f"episode_{row['episode_index']:06d}.parquet"
        parquet_local = parquet_root / row["partition"] / row["task"] / local_name
        parquet_receipt = parquet_receipts[parquet_remote]
        if not parquet_local.is_file():
            raise FileNotFoundError(parquet_local)
        if (
            parquet_local.stat().st_size != parquet_receipt["bytes"]
            or sha256_file(parquet_local) != parquet_receipt["sha256"]
        ):
            raise ValueError(f"local TRAIN Parquet differs from pinned receipt: {parquet_local}")
        version_path = row["source_path"].split("/lerobot/extras/")[0]
        episode = row["episode_index"]
        video_remote = (
            f"{version_path}/lerobot/videos/chunk-{episode // 1000:03d}/{CAMERA}/"
            f"episode_{episode:06d}.mp4"
        )
        plan_rows.append(
            {
                "task": row["task"],
                "partition": row["partition"],
                "episode_index": episode,
                "group_id": row["group_id"],
                "source_path": row["source_path"],
                "selection_sha256": row["selection_sha256"],
                "parquet_source_path": parquet_remote,
                "parquet_local_path": str(parquet_local),
                "parquet_sha256": parquet_receipt["sha256"],
                "video_source_path": video_remote,
            }
        )
    return {
        "source": {
            "repo_id": REPO_ID,
            "revision": REVISION,
            "camera": CAMERA,
            "license": "CC BY 4.0",
        },
        "inputs": {
            "group_result_sha256": sha256_file(group_result_path),
            "group_rows_sha256": sha256_file(group_rows_path),
            "combined_split_sha256": sha256_file(combined_split_path),
            "source_files_sha256": sha256_file(source_files_path),
        },
        "scope": {
            "train_only": True,
            "validation_or_prior_labels_read": False,
            "model_fit_or_evaluation": False,
        },
        "sample": plan_rows,
    }


def preflight(plan: dict[str, Any]) -> dict[str, Any]:
    session = requests.Session()
    session.headers["User-Agent"] = "tiny-omni-robocasa60-media-alignment/1"
    listings: dict[str, dict[str, dict[str, Any]]] = {}
    total_bytes = 0
    output_rows = []
    for row in plan["sample"]:
        base_path = row["video_source_path"].split("/lerobot/videos/")[0]
        if base_path not in listings:
            listings[base_path] = _tree_files(session, base_path)
        size, digest = _expected_file(listings[base_path], row["video_source_path"])
        total_bytes += size
        output_rows.append({**row, "video_bytes": size, "video_sha256": digest})
    if total_bytes > MAX_SAMPLE_MEDIA_BYTES:
        raise ValueError(f"selected video sample exceeds 200 MiB: {total_bytes}")
    return {
        **plan,
        "preflight": {
            "sample_video_bytes": total_bytes,
            "max_bytes": MAX_SAMPLE_MEDIA_BYTES,
            "downloaded": False,
        },
        "sample": output_rows,
    }


def run_alignment(plan: dict[str, Any], *, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    session = requests.Session()
    session.headers["User-Agent"] = "tiny-omni-robocasa60-media-alignment/1"
    results = []
    downloaded_bytes = 0
    for row in plan["sample"]:
        video_name = f"{row['task']}__episode_{row['episode_index']:06d}.mp4"
        output_video = output_dir / "media" / video_name
        output_video.parent.mkdir(parents=True, exist_ok=True)
        _download_verified(
            session,
            row["video_source_path"],
            output_video,
            row["video_sha256"],
            row["video_bytes"],
        )
        downloaded_bytes += row["video_bytes"]
        example = {
            "task": row["task"],
            "partition": row["partition"],
            "episode_index": row["episode_index"],
            "group_id": row["group_id"],
            "parquet_path": row["parquet_local_path"],
        }
        metrics = _audit_pair(example, output_video)
        results.append({"status": "PASS" if _alignment_pass(metrics) else "FAIL", **metrics})
    return {
        "status": "TRAIN_ONLY_EXTENDED_MEDIA_ACTION_ALIGNMENT",
        "source": plan["source"],
        "inputs": plan["inputs"],
        "scope": {
            "sample_tasks": len(results),
            "pass_count": sum(item["status"] == "PASS" for item in results),
            "downloaded_video_bytes": downloaded_bytes,
            "validation_or_prior_labels_read": False,
            "model_fit_or_evaluation": False,
            "gpu_used": False,
            "paid_compute_used": False,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-result", type=Path, required=True)
    parser.add_argument("--group-rows", type=Path, required=True)
    parser.add_argument("--combined-split", type=Path, required=True)
    parser.add_argument("--source-files", type=Path, required=True)
    parser.add_argument("--parquet-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.preflight_only:
        if args.plan is not None:
            parser.error("--plan cannot be combined with --preflight-only")
        report = preflight(
            build_plan(
                group_result_path=args.group_result,
                group_rows_path=args.group_rows,
                combined_split_path=args.combined_split,
                source_files_path=args.source_files,
                parquet_root=args.parquet_root,
            )
        )
    else:
        if args.plan is None:
            parser.error("--plan is required for media download/alignment")
        plan = _load_json(args.plan)
        artifact_dir = args.output.parent / f"{args.output.stem}-artifacts"
        report = run_alignment(plan, output_dir=artifact_dir)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.get("preflight", report.get("scope")), indent=2))


if __name__ == "__main__":
    main()
