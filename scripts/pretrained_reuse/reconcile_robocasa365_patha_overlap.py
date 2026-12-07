"""Reconcile frozen scene and media identities across two RoboCasa pilots."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _all_groups(split: dict[str, Any]) -> set[str]:
    if isinstance(split.get("train_scene_groups"), list):
        groups = set(split["train_scene_groups"]) | set(split.get("validation_scene_groups", []))
    elif isinstance(split.get("episodes"), list):
        groups = {
            str(row["scene_group"]).replace("layout=", "").replace(";style=", ":")
            for row in split["episodes"]
        }
    else:
        raise ValueError("unsupported scene-split schema")
    overlap = (
        set(split.get("train_scene_groups", [])) & set(split.get("validation_scene_groups", []))
        if isinstance(split.get("train_scene_groups"), list)
        else set()
    )
    if not groups or overlap:
        raise ValueError("split groups are empty or overlap")
    return groups


def _archive_media_hashes(archive_path: Path, allowed_groups: set[str]) -> dict[str, set[str]]:
    """Hash video payloads only for episodes in the supplied frozen groups."""
    selected_episodes: set[str] = set()
    media_hashes: set[str] = set()
    with tarfile.open(archive_path, "r:") as archive:
        members = {member.name: member for member in archive.getmembers() if member.isfile()}
        for name, _member in members.items():
            if not name.startswith("lerobot/data/") or not name.endswith(".parquet"):
                continue
            episode = Path(name).stem.removeprefix("episode_")
            metadata_name = f"lerobot/extras/episode_{episode}/ep_meta.json"
            metadata_member = members.get(metadata_name)
            if metadata_member is None:
                raise ValueError(f"missing {metadata_name}")
            metadata_stream = archive.extractfile(metadata_member)
            if metadata_stream is None:
                raise OSError(f"cannot read {metadata_name}")
            metadata = json.load(metadata_stream)
            group = f"{metadata['layout_id']}:{metadata['style_id']}"
            if group in allowed_groups:
                selected_episodes.add(episode)
        for name, member in members.items():
            if not name.endswith(".mp4"):
                continue
            episode = Path(name).stem.removeprefix("episode_")
            if episode not in selected_episodes:
                continue
            payload = archive.extractfile(member)
            if payload is None:
                raise OSError(f"cannot read {name}")
            digest = hashlib.sha256()
            while block := payload.read(8 * 1024 * 1024):
                digest.update(block)
            media_hashes.add(digest.hexdigest())
    return {"episodes": selected_episodes, "media_sha256": media_hashes}


def reconcile(
    *,
    prior_archives: dict[str, Path],
    candidate_archives: dict[str, Path],
    prior_groups: set[str],
    candidate_groups: set[str],
) -> dict[str, Any]:
    prior_media: dict[str, set[str]] = {}
    for task, path in sorted(prior_archives.items()):
        prior_media[task] = _archive_media_hashes(path, prior_groups)["media_sha256"]
    candidate_media: dict[str, set[str]] = {}
    candidate_episode_counts: dict[str, int] = {}
    for task, path in sorted(candidate_archives.items()):
        result = _archive_media_hashes(path, candidate_groups)
        candidate_media[task] = result["media_sha256"]
        candidate_episode_counts[task] = len(result["episodes"])
    intersections = {
        f"{new_task} vs {old_task}": sorted(new_hashes & old_hashes)
        for new_task, new_hashes in candidate_media.items()
        for old_task, old_hashes in prior_media.items()
    }
    return {
        "prior_media_counts": {key: len(value) for key, value in sorted(prior_media.items())},
        "candidate_selected_episode_counts": dict(sorted(candidate_episode_counts.items())),
        "candidate_media_counts": {
            key: len(value) for key, value in sorted(candidate_media.items())
        },
        "candidate_media_cross_task_overlap": {
            f"{left} vs {right}": sorted(candidate_media[left] & candidate_media[right])
            for index, left in enumerate(sorted(candidate_media))
            for right in sorted(candidate_media)[index + 1 :]
        },
        "prior_to_candidate_media_overlap": intersections,
        "all_prior_candidate_media_disjoint": all(not value for value in intersections.values()),
        "all_candidate_media_cross_task_disjoint": all(
            not value for value in
            {
                f"{left} vs {right}": sorted(candidate_media[left] & candidate_media[right])
                for index, left in enumerate(sorted(candidate_media))
                for right in sorted(candidate_media)[index + 1 :]
            }.values()
        ),
    }


def _archive_rows(value: Any) -> dict[str, dict[str, Any]]:
    rows = value.get("results")
    if isinstance(rows, list):
        return {
            row["task"]: {
                **row,
                "local_path": row.get("local_path", row.get("path")),
            }
            for row in rows
        }
    if isinstance(rows, dict):
        return rows
    raise ValueError("archive receipt is missing results")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-split", type=Path, required=True)
    parser.add_argument("--prior-receipt", type=Path, required=True)
    parser.add_argument("--candidate-split-audit", type=Path, required=True)
    parser.add_argument("--candidate-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    prior_split = json.loads(args.prior_split.read_text(encoding="utf-8"))
    prior_receipt = json.loads(args.prior_receipt.read_text(encoding="utf-8"))
    candidate_split_audit = json.loads(
        args.candidate_split_audit.read_text(encoding="utf-8")
    )
    candidate_receipt = json.loads(args.candidate_receipt.read_text(encoding="utf-8"))
    prior_rows = _archive_rows(prior_receipt)
    candidate_rows = {row["task"]: row for row in candidate_receipt}
    prior_groups = _all_groups(prior_split)
    candidate_split = candidate_split_audit["group_split"]
    candidate_groups = _all_groups(candidate_split)
    prior_archives = {task: Path(row["local_path"]) for task, row in prior_rows.items()}
    candidate_archives = {
        task: Path(row["local_path"]) for task, row in candidate_rows.items()
    }
    for task, row in prior_rows.items():
        path = prior_archives[task]
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"prior archive hash mismatch: {task}")
    for task, row in candidate_rows.items():
        path = candidate_archives[task]
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"candidate archive hash mismatch: {task}")
    result = reconcile(
        prior_archives=prior_archives,
        candidate_archives=candidate_archives,
        prior_groups=prior_groups,
        candidate_groups=candidate_groups,
    )
    result.update(
        {
            "status": "PASS_SCENE_AND_MEDIA_IDENTITY_RECONCILIATION"
            if result["all_prior_candidate_media_disjoint"]
            and result["all_candidate_media_cross_task_disjoint"]
            and not prior_groups & candidate_groups
            else "FAIL_IDENTITY_OVERLAP",
            "prior_group_count": len(prior_groups),
            "candidate_group_count": len(candidate_groups),
            "prior_candidate_group_overlap": sorted(prior_groups & candidate_groups),
            "input_sha256": {
                "prior_split": sha256_file(args.prior_split),
                "prior_receipt": sha256_file(args.prior_receipt),
                "candidate_split_audit": sha256_file(args.candidate_split_audit),
                "candidate_receipt": sha256_file(args.candidate_receipt),
            },
            "prior_archive_sha256": {
                task: row["sha256"] for task, row in sorted(prior_rows.items())
            },
            "candidate_archive_sha256": {
                task: row["sha256"] for task, row in sorted(candidate_rows.items())
            },
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
