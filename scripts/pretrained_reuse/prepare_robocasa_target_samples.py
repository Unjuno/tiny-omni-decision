"""Build fixed evaluation windows from the verified RoboCasa target archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_robocasa_target_archive import (
    EXPECTED_TASK,
    _hash_file,
)
from scripts.pretrained_reuse.freeze_robocasa_scene_split import (
    SOURCE_REVISION,
    _load_episode_groups,
)
from scripts.pretrained_reuse.prepare_robocasa_samples import prepare_samples


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def prepare_target_samples(
    archive_path: Path,
    audit_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    archive_hash = _hash_file(archive_path, "sha256")
    if (
        audit.get("archive_gate_status") != "pass"
        or audit.get("scene_overlap_gate_status") != "pass"
        or audit.get("computed_archive_sha256") != archive_hash
    ):
        raise ValueError("target archive has not passed its pinned integrity and scene gates")
    episodes, info = _load_episode_groups(archive_path)
    if info.get("fps") != 20:
        raise ValueError("target archive frame rate differs from frozen 20 Hz protocol")
    manifest_episodes = [
        {
            "task": EXPECTED_TASK,
            **row,
            "split": "target",
        }
        for row in sorted(episodes, key=lambda item: item["episode_index"])
    ]
    episode_order = [row["episode_index"] for row in manifest_episodes]
    if episode_order != list(range(len(manifest_episodes))):
        raise ValueError("target episode IDs are not a contiguous fixed roster")
    split_hash = _canonical_json_sha256(
        [
            [row["task"], row["episode_index"], row["scene_group"], row["split"]]
            for row in manifest_episodes
        ]
    )
    sample_manifest = {
        "schema_version": 1,
        "source": "RoboCasa target human teleoperation evaluation-only holdout",
        "source_repository_revision": SOURCE_REVISION,
        "license": "CC-BY-4.0 (pinned upstream README; attribution required)",
        "split_name": "target",
        "group_key": ["layout_id", "style_id"],
        "archive_receipts": [
            {
                "task": EXPECTED_TASK,
                "archive_name": archive_path.name,
                "bytes": archive_path.stat().st_size,
                "sha256": archive_hash,
                "episodes": len(manifest_episodes),
                "frames": info.get("total_frames"),
                "videos": info.get("total_videos"),
                "fps": info.get("fps"),
            }
        ],
        "target_archive_sha256": archive_hash,
        "split_hash": split_hash,
        "episodes": manifest_episodes,
    }
    output_dir.mkdir(parents=True)
    manifest_path = output_dir / "target-sample-manifest.json"
    manifest_path.write_text(
        json.dumps(sample_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    config = prepare_samples(
        [(EXPECTED_TASK, archive_path)],
        manifest_path,
        output_dir / "samples",
        stage_label_origin="not present in target archive; target subtask annotations unused",
    )
    records_path = output_dir / "samples" / "records.jsonl"
    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if any(row["split"] != "target" or row["task"] != EXPECTED_TASK for row in records):
        raise ValueError("target sample builder emitted a non-target or unexpected task row")
    sample_ids = [row["sample_id"] for row in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("target sample IDs are not unique")
    with np.load(output_dir / "samples" / "targets-and-inputs.npz", allow_pickle=False) as arrays:
        for key in ("state_sequences", "action_targets", "future_state_targets"):
            if not np.isfinite(arrays[key]).all():
                raise ValueError(f"target sample array contains non-finite values: {key}")
        sample_count = len(arrays["action_targets"])
    if sample_count != len(records) or sample_count == 0:
        raise ValueError("target sample array and record coverage differs")
    config["target_episode_count"] = len(manifest_episodes)
    config["target_scene_group_count"] = len(
        {(row["layout_id"], row["style_id"]) for row in manifest_episodes}
    )
    config["target_sample_order_sha256"] = hashlib.sha256(
        "\n".join(sample_ids).encode("utf-8")
    ).hexdigest()
    config["target_sample_records_sha256"] = _hash_file(records_path, "sha256")
    config["target_manifest_sha256"] = _hash_file(manifest_path, "sha256")
    config["dropped_invalid_samples"] = 0
    config_path = output_dir / "samples" / "config.json"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result = {
        "schema_version": 1,
        "status": "prepared_all_target_episodes",
        "archive_sha256": archive_hash,
        "target_sample_manifest_sha256": _hash_file(manifest_path, "sha256"),
        "target_sample_config_sha256": _hash_file(config_path, "sha256"),
        "target_sample_records_sha256": _hash_file(records_path, "sha256"),
        "target_sample_order_sha256": config["target_sample_order_sha256"],
        "target_episode_count": len(manifest_episodes),
        "target_scene_group_count": config["target_scene_group_count"],
        "target_sample_count": sample_count,
        "dropped_invalid_samples": 0,
        "queries_per_episode_min": min(
            sum(row["episode_index"] == episode for row in records)
            for episode in episode_order
        ),
        "queries_per_episode_max": max(
            sum(row["episode_index"] == episode for row in records)
            for episode in episode_order
        ),
        "instruction_count": len({row["instruction"] for row in records}),
        "video_key": config["video_key"],
        "context_indices": config["context_indices"],
        "query_step_frames": config["query_step_frames"],
        "future_offset_frames": config["future_offset_frames"],
        "target_predictions_generated": False,
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_target_samples(args.archive, args.audit, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
