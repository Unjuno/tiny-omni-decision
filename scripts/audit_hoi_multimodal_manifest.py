"""Audit only the public Hoi! download index for aligned video/force/tactile groups.

This tool fetches the small JSON index only. It never downloads dataset media.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import PurePosixPath
from typing import Any
from urllib.request import urlopen

MANIFEST_URL = (
    "https://timengelbracht.github.io/Hoi-Dataset-Website/static/data/manifest.json"
)
_CHUNK_SUFFIX = re.compile(r"-\d+(?=\.zip$)", re.IGNORECASE)
_RECORDING_SUFFIX = re.compile(r"_(?:vrs|bag)$", re.IGNORECASE)


def audit_manifest_bytes(payload: bytes) -> dict[str, Any]:
    """Summarize the manifest and identify path-matched synchronized stream groups."""
    try:
        entries = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("manifest must be a UTF-8 JSON array") from exc
    if not isinstance(entries, list):
        raise ValueError("manifest must be a JSON array")

    total_bytes = 0
    indexed_locations: set[str] = set()
    groups: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("every manifest row must be an object")
        path = entry.get("path")
        size = entry.get("size")
        if not isinstance(path, str) or not isinstance(size, int) or size < 0:
            raise ValueError("manifest rows require a path and non-negative integer size")

        total_bytes += size
        parts = PurePosixPath(path).parts
        if len(parts) < 5:
            continue
        location, recording_type, module, recording, filename = (
            parts[0],
            parts[1],
            parts[2],
            parts[3],
            parts[-1],
        )
        if recording_type not in {"gripper", "hand", "wrist", "umi", "leica"}:
            continue
        indexed_locations.add(location)

        normalized_recording = _RECORDING_SUFFIX.sub("", recording)
        normalized_file = _CHUNK_SUFFIX.sub("", filename).lower()
        if recording_type == "gripper" and module == "aria_gripper":
            if normalized_file == "camera_rgb.zip":
                groups[(location, normalized_recording)]["camera_rgb"].append(
                    {"path": path, "size": size}
                )
        elif recording_type == "gripper" and module == "gripper":
            if normalized_file in {"force_torque.zip", "digit.zip"}:
                stream = normalized_file.removesuffix(".zip")
                groups[(location, normalized_recording)][stream].append(
                    {"path": path, "size": size}
                )

    aligned_groups: list[dict[str, Any]] = []
    for (location, recording), streams in sorted(groups.items()):
        if not all(streams.get(key) for key in ("camera_rgb", "force_torque", "digit")):
            continue
        stream_sizes = {
            stream: sum(item["size"] for item in streams[stream])
            for stream in ("camera_rgb", "force_torque", "digit")
        }
        paths = [
            item["path"]
            for stream in ("camera_rgb", "force_torque", "digit")
            for item in streams[stream]
        ]
        aligned_groups.append(
            {
                "location": location,
                "recording_group": recording,
                "stream_sizes_bytes": stream_sizes,
                "selected_bytes": sum(stream_sizes.values()),
                "paths": paths,
            }
        )

    selected_bytes = sum(group["selected_bytes"] for group in aligned_groups)
    smallest_group = min(
        aligned_groups, key=lambda group: group["selected_bytes"], default=None
    )
    return {
        "manifest_url": MANIFEST_URL,
        "manifest_sha256": hashlib.sha256(payload).hexdigest(),
        "entry_count": len(entries),
        "indexed_location_count": len(indexed_locations),
        "indexed_total_bytes": total_bytes,
        "interaction_split_metadata_count": sum(
            isinstance(item.get("path"), str)
            and "interaction_splitting_info" in item["path"]
            for item in entries
        ),
        "labels_json_count": sum(
            isinstance(item.get("path"), str)
            and PurePosixPath(item["path"]).name == "labels.json"
            for item in entries
        ),
        "aligned_video_force_tactile_group_count": len(aligned_groups),
        "aligned_video_force_tactile_location_count": len(
            {group["location"] for group in aligned_groups}
        ),
        "aligned_video_force_tactile_total_bytes": selected_bytes,
        "smallest_aligned_group": smallest_group,
        "aligned_groups": aligned_groups,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-file",
        help="audit a previously saved manifest instead of fetching the official JSON index",
    )
    args = parser.parse_args()
    if args.manifest_file:
        with open(args.manifest_file, "rb") as source:
            payload = source.read()
    else:
        with urlopen(MANIFEST_URL, timeout=30) as response:  # noqa: S310
            payload = response.read()
    json.dump(audit_manifest_bytes(payload), sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
