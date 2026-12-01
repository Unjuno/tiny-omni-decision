"""Freeze a prepare_robocasa_samples manifest from a metadata-only audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze_manifest(
    audit_path: Path,
    receipt_path: Path,
    drawer_receipt_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    drawer = json.loads(drawer_receipt_path.read_text(encoding="utf-8"))
    if audit.get("source_repository") != "robocasa/robocasa":
        raise ValueError("unexpected source repository")
    if audit.get("source_revision") != "e1e5355827e76b937255d252d053017e9a225bbd":
        raise ValueError("unexpected pinned source revision")
    if audit.get("validation_fraction") != 0.5 or audit.get("seed") != 17:
        raise ValueError("sample manifest requires the frozen seed-17 50% split")
    if audit.get("split_policy") != (
        "seeded-greedy-task-instruction-stratification-by-layout-style-group-v1"
    ):
        raise ValueError("unexpected split policy")
    if receipt.get("source_repository_revision") != audit["source_revision"]:
        raise ValueError("download receipt revision differs from audit")
    if drawer.get("source_revision") != audit["source_revision"]:
        raise ValueError("drawer receipt revision differs from audit")

    receipts = receipt.get("results", [])
    receipts.append(drawer)
    expected_hashes = {row["task"]: row["sha256"] for row in receipts}
    audited_hashes = {task: data["archive_sha256"] for task, data in audit["tasks"].items()}
    if expected_hashes != audited_hashes:
        raise ValueError("archive hashes differ between source receipt and audit")

    episodes = []
    groups_by_split: dict[str, dict[str, str]] = {"train": {}, "validation": {}}
    for task, task_data in sorted(audit["tasks"].items()):
        for row in task_data["episodes"]:
            split = row["split"]
            group = row["scene_group"]
            existing = groups_by_split[split].setdefault(group, split)
            if existing != split:
                raise ValueError("scene group crosses splits")
            episodes.append(
                {
                    "task_name": row["task_name"],
                    "episode_index": int(row["episode_index"]),
                    "scene_group": group,
                    "split": split,
                    "task": task,
                    "layout_id": int(group.split(":")[0]),
                    "style_id": int(group.split(":")[1]),
                }
            )
    if groups_by_split["train"].keys() & groups_by_split["validation"].keys():
        raise ValueError("layout/style group overlap across splits")
    episodes.sort(key=lambda row: (row["task"], row["episode_index"]))
    manifest = {
        "schema_version": 1,
        "source_repository": audit["source_repository"],
        "source_repository_revision": audit["source_revision"],
        "split_hash": audit["split_manifest_sha256"],
        "split_policy": audit["split_policy"],
        "archive_receipts": [
            {"task": row["task"], "sha256": row["sha256"], "bytes": row["bytes"]}
            for row in receipts
        ],
        "episodes": episodes,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    output_path.write_text(payload, encoding="utf-8")
    return {
        "output": str(output_path),
        "sha256": sha256_file(output_path),
        "episodes": len(episodes),
        "train_groups": len(groups_by_split["train"]),
        "validation_groups": len(groups_by_split["validation"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--drawer-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            freeze_manifest(args.audit, args.receipt, args.drawer_receipt, args.output),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
