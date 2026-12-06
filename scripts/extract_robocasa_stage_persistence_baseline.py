"""Extract fixed q/q+20 stage labels as a non-product persistence baseline."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.extract_robocasa_frozen_videoprism_features import (
    DATA_ARCHIVE_SHA256,
    _episode_assignments,
    _ordered_examples,
    _read_manifest,
    ordered_id_sha256,
    sha256_file,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _parquet_members(members: list[tarfile.TarInfo]) -> dict[int, tarfile.TarInfo]:
    found: dict[int, tarfile.TarInfo] = {}
    for member in members:
        if not member.isfile() or not member.name.endswith(".parquet"):
            continue
        match = re.search(r"episode_([0-9]+)", member.name)
        if match:
            found[int(match.group(1))] = member
    return found


def extract_stage_pairs(archive_path: Path, manifest_path: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    if sha256_file(archive_path) != DATA_ARCHIVE_SHA256:
        raise ValueError("RoboCasa archive SHA-256 differs from the pinned value")
    manifest = _read_manifest(manifest_path)
    assignments = _episode_assignments(manifest)
    result: dict[str, Any] = {
        "source_archive_sha256": DATA_ARCHIVE_SHA256,
        "split_ids_sha256": {},
        "splits": {},
        "status": "PASS_STAGE_PERSISTENCE_BASELINE_DATA",
        "target_split_accessed": False,
        "product_input": False,
    }
    with tarfile.open(archive_path, "r:") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        parquet = _parquet_members(members)
        episodes_member = next(
            member for member in members if member.name.endswith("meta/episodes.jsonl")
        )
        stream = archive.extractfile(episodes_member)
        if stream is None:
            raise OSError("could not read episodes metadata")
        episodes = {
            int(row["episode_index"]): row
            for row in (json.loads(line) for line in stream.read().decode().splitlines())
        }
        for split in ("train", "validation"):
            rows = _ordered_examples(episodes, assignments[split], split)
            sample_ids = [row["id"] for row in rows]
            digest = ordered_id_sha256(sample_ids)
            if digest != manifest[split]["sample_ids_sha256"]:
                raise ValueError(f"{split} order differs from the frozen split manifest")
            stage_by_episode: dict[int, Any] = {}
            for episode in dict.fromkeys(row["episode"] for row in rows):
                member = parquet.get(episode)
                if member is None:
                    raise FileNotFoundError(f"missing parquet for episode {episode}")
                source = archive.extractfile(member)
                if source is None:
                    raise OSError(f"could not read parquet for episode {episode}")
                table = pq.read_table(
                    io.BytesIO(source.read()), columns=["annotation.human.subtask_name"]
                )
                stage_by_episode[episode] = table["annotation.human.subtask_name"].to_numpy()
            current: list[int] = []
            future: list[int] = []
            for row in rows:
                stage = stage_by_episode[row["episode"]]
                current.append(int(stage[row["query_frame"]]))
                future.append(int(stage[row["future_frame"]]))
            result["split_ids_sha256"][split] = digest
            result["splits"][split] = {
                "sample_ids": sample_ids,
                "query_frames": [row["query_frame"] for row in rows],
                "episode_lengths": [row["episode_length"] for row in rows],
                "stage_at_query": current,
                "future_stage": future,
            }
    return result


def main() -> None:
    args = _args()
    archive = args.archive.resolve(strict=True)
    manifest = args.split_manifest.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite persistence data: {output}")
    result = extract_stage_pairs(archive, manifest)
    result["split_manifest_sha256"] = sha256_file(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "splits"}, indent=2))


if __name__ == "__main__":
    main()
