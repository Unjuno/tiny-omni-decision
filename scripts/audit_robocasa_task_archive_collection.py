"""Audit several pinned RoboCasa task archives against prior local data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

if __package__:
    from scripts.audit_robocasa_dataset_archive import audit_archive
else:
    from audit_robocasa_dataset_archive import audit_archive


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_candidate_identities(
    audits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize scene/media overlap without treating episodes as independent."""
    task_groups = {
        task: set(report["scene_group_episode_counts"])
        for task, report in audits.items()
    }
    task_videos = {
        task: set(report["video_sha256s"]) for task, report in audits.items()
    }
    prior_overlap_groups = {
        group
        for report in audits.values()
        for group in report["scene_group_overlap_with_prior"]
    }
    all_groups = set().union(*task_groups.values()) if task_groups else set()
    all_videos = set().union(*task_videos.values()) if task_videos else set()
    pairs: list[dict[str, Any]] = []
    tasks = sorted(audits)
    for index, left in enumerate(tasks):
        for right in tasks[index + 1 :]:
            group_overlap = sorted(task_groups[left] & task_groups[right])
            video_overlap = task_videos[left] & task_videos[right]
            if not group_overlap and not video_overlap:
                continue
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "scene_group_overlap": group_overlap,
                    "scene_group_overlap_count": len(group_overlap),
                    "exact_video_sha256_overlap_count": len(video_overlap),
                }
            )
    return {
        "task_count": len(audits),
        "union_scene_group_count": len(all_groups),
        "scene_groups_overlapping_prior_local_archives": sorted(prior_overlap_groups),
        "scene_group_overlap_with_prior_count": len(prior_overlap_groups),
        "fresh_scene_groups_relative_to_prior_local_archives": sorted(
            all_groups - prior_overlap_groups
        ),
        "fresh_scene_group_count": len(all_groups - prior_overlap_groups),
        "union_video_sha256_count": len(all_videos),
        "pairwise_candidate_overlaps": pairs,
        "pairwise_candidate_overlap_pair_count": len(pairs),
    }


def audit_collection(
    receipt_path: Path,
    prior_root: Path,
    *,
    expected_revision: str,
) -> dict[str, Any]:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    if not isinstance(receipt, list) or not receipt:
        raise ValueError("download receipt must be a non-empty JSON list")
    audits: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, Any]] = {}
    for row in receipt:
        task = str(row["task"])
        if task in audits:
            raise ValueError(f"duplicate task in receipt: {task}")
        if row.get("revision") != expected_revision:
            raise ValueError(f"{task} is not pinned to {expected_revision}")
        archive = Path(row["local_path"]).resolve(strict=True)
        actual_sha256 = sha256_file(archive)
        expected_sha256 = str(row["sha256"]).lower()
        if actual_sha256 != expected_sha256:
            raise ValueError(f"{task} archive hash differs from its receipt")
        if archive.stat().st_size != int(row["bytes"]):
            raise ValueError(f"{task} archive size differs from its receipt")
        audits[task] = audit_archive(
            archive,
            prior_root,
            expected_sha256=expected_sha256,
        )
        sources[task] = {
            "revision": expected_revision,
            "source_path": row["path"],
            "local_path": str(archive),
            "bytes": archive.stat().st_size,
            "sha256": actual_sha256,
        }
    return {
        "status": "DATA_QUALITY_SCREEN_ONLY",
        "expected_revision": expected_revision,
        "receipt_path": str(receipt_path.resolve()),
        "receipt_sha256": sha256_file(receipt_path),
        "prior_archive_root": str(prior_root.resolve()),
        "sources": sources,
        "task_audits": audits,
        "collection_identity": compare_candidate_identities(audits),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--prior-root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    result = audit_collection(
        args.receipt,
        args.prior_root,
        expected_revision=args.revision,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["collection_identity"], indent=2))
    print(f"output_sha256={sha256_file(args.output)}")


if __name__ == "__main__":
    main()
