from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from tiny_omni_decision.fairplay_spatial import build_split_rows, summarize_split_rows

PINNED_SPLITS = {
    "train": "b47a45af24cab9657d4096a9f960c2e5c8afc38af15f93862ee871f4f98b3997",
    "validation": "d615ffea53d8c2f1b257e980d3c292af13c163f9830031164e052e8590eb1910",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_pinned_ids(path: Path, split: str) -> tuple[list[str], str]:
    payload = path.read_bytes()
    digest = sha256_bytes(payload)
    if digest != PINNED_SPLITS[split]:
        raise ValueError(f"{split} split hash mismatch: {digest}")
    ids = [Path(line.strip()).stem for line in payload.decode("utf-8").splitlines() if line.strip()]
    if not ids or any(not clip_id.isdigit() for clip_id in ids):
        raise ValueError(f"{split} split contains empty or malformed IDs")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{split} split contains duplicate IDs")
    return ids, digest


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    encoded = data.encode("utf-8")
    path.write_bytes(encoded)
    return sha256_bytes(encoded)


def build_manifest(train_path: Path, validation_path: Path, output_dir: Path) -> dict[str, Any]:
    train_ids, train_hash = read_pinned_ids(train_path, "train")
    validation_ids, validation_hash = read_pinned_ids(validation_path, "validation")
    overlap = set(train_ids) & set(validation_ids)
    if overlap:
        raise ValueError(f"train/validation clip overlap: {len(overlap)}")

    train_rows = build_split_rows(train_ids, "train")
    validation_rows = build_split_rows(validation_ids, "validation")
    train_summary = summarize_split_rows(train_rows)
    validation_summary = summarize_split_rows(validation_rows)
    output_dir.mkdir(parents=True, exist_ok=False)
    train_sha = write_jsonl(output_dir / "train.jsonl", train_rows)
    validation_sha = write_jsonl(output_dir / "validation.jsonl", validation_rows)
    manifest = {
        "schema_version": 1,
        "status": "PREFLIGHT_ONLY_NOT_ADMITTED_FOR_QUALITY_CLAIMS",
        "task_id": "fairplay_lr_transform_parity_v1",
        "source": {
            "repository": "facebookresearch/FAIR-Play",
            "revision": "2666d6caf2d126ae43a84841e94e0c9ae24b3e2d",
            "split_repository": "SheldonTsui/PseudoBinaural_CVPR2021",
            "split_revision": "87f7be08d41748995c561ad1dc7bda453d4ee553",
            "split_name": "split1",
        },
        "target": {
            "options": ["different", "same"],
            "rule": (
                "same iff the applied audio-channel-swap and "
                "video-horizontal-reflection bits are equal"
            ),
            "claim_limit": (
                "relative transform parity only; original physical AV orientation "
                "is not independently verified"
            ),
            "unimodal_accuracy_ceiling_by_construction": 0.5,
        },
        "split_integrity": {
            "train_ids_sha256": train_hash,
            "validation_ids_sha256": validation_hash,
            "train_validation_clip_overlap": 0,
            "test_ids_loaded": False,
            "scene_grouping": (
                "reported by split authors; not independently recomputable "
                "from ID-only lists"
            ),
            "performer_or_session_disjointness": "UNKNOWN",
        },
        "train": {**train_summary, "jsonl_sha256": train_sha},
        "validation": {**validation_summary, "jsonl_sha256": validation_sha},
        "remaining_gates": {
            "participant_use_scope": "UNKNOWN",
            "validation_group_count_below_provisional_200": validation_summary["groups"] < 200,
            "physical_orientation_truth": "not independently verified",
            "stereo_preserving_audio_runtime": "not implemented or evaluated",
            "spatial_video_features": "not evaluated",
            "model_quality": "not evaluated",
        },
        "access": {
            "train_media_reused_from_existing_artifact": True,
            "new_media_downloaded": False,
            "validation_media_opened": False,
            "test_media_or_labels_accessed": False,
            "model_or_gpu_used": False,
            "paid_compute": False,
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the metadata-only FAIR-Play transform-parity task plan"
    )
    parser.add_argument("--train-split", type=Path, required=True)
    parser.add_argument("--validation-split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build_manifest(args.train_split, args.validation_split, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
