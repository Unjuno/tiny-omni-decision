"""Audit a downloaded BridgeData ZIP central directory without reading media.

The input must be the exact byte range covering the archive's central directory.
The report and episode JSONL contain index metadata only, not media payloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import re
import statistics
import struct
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

CENTRAL_HEADER = struct.Struct("<I6H3I5H2I")
CENTRAL_SIGNATURE = 0x02014B50
ZIP64_EXTRA_ID = 0x0001
FRAME_RE = re.compile(r"^im_(\d+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)
SESSION_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")


def _zip64_values(
    extra: bytes, need_uncompressed: bool, need_compressed: bool, need_offset: bool, need_disk: bool
) -> tuple[int | None, ...]:
    cursor = 0
    while cursor + 4 <= len(extra):
        field_id, field_size = struct.unpack_from("<HH", extra, cursor)
        cursor += 4
        field = extra[cursor : cursor + field_size]
        cursor += field_size
        if field_id != ZIP64_EXTRA_ID:
            continue
        at = 0
        result: list[int | None] = [None, None, None, None]
        for index, required in enumerate(
            (need_uncompressed, need_compressed, need_offset, need_disk)
        ):
            if not required:
                continue
            width = 4 if index == 3 else 8
            if at + width > len(field):
                raise ValueError("truncated ZIP64 extended information extra field")
            result[index] = int.from_bytes(field[at : at + width], "little")
            at += width
        return tuple(result)
    if any((need_uncompressed, need_compressed, need_offset, need_disk)):
        raise ValueError("ZIP64 sentinel found without extended information")
    return (None, None, None, None)


def _member_fields(data: mmap.mmap, offset: int) -> tuple[dict[str, Any], int]:
    if offset + CENTRAL_HEADER.size > len(data):
        raise ValueError("truncated central-directory header")
    fields = CENTRAL_HEADER.unpack_from(data, offset)
    if fields[0] != CENTRAL_SIGNATURE:
        raise ValueError(f"unexpected central-directory signature at byte {offset}")

    (
        signature,
        _made,
        _needed,
        flags,
        method,
        _time,
        _date,
        crc,
        compressed,
        uncompressed,
        name_len,
        extra_len,
        comment_len,
        disk_start,
        _internal_attr,
        _external_attr,
        local_offset,
    ) = fields
    start = offset + CENTRAL_HEADER.size
    name_bytes = data[start : start + name_len]
    extra = data[start + name_len : start + name_len + extra_len]
    next_offset = start + name_len + extra_len + comment_len
    if next_offset > len(data):
        raise ValueError("central-directory entry exceeds input bounds")
    encoding = "utf-8" if flags & 0x0800 else "cp437"
    name = name_bytes.decode(encoding, errors="strict")

    needs = (
        uncompressed == 0xFFFFFFFF,
        compressed == 0xFFFFFFFF,
        local_offset == 0xFFFFFFFF,
        disk_start == 0xFFFF,
    )
    if any(needs):
        zip64_uncompressed, zip64_compressed, zip64_offset, zip64_disk = _zip64_values(
            extra, *needs
        )
        if zip64_uncompressed is not None:
            uncompressed = zip64_uncompressed
        if zip64_compressed is not None:
            compressed = zip64_compressed
        if zip64_offset is not None:
            local_offset = zip64_offset
        if zip64_disk is not None:
            disk_start = zip64_disk
    if disk_start != 0:
        raise ValueError("multi-disk ZIP members are unsupported")

    return (
        {
            "name": name,
            "crc32": f"{crc:08x}",
            "compressed_bytes": compressed,
            "uncompressed_bytes": uncompressed,
            "local_header_offset": local_offset,
            "compression_method": method,
            "flags": flags,
        },
        next_offset,
    )


def _episode_and_session(member_name: str) -> tuple[str, str, str] | None:
    path = PurePosixPath(member_name)
    parts = path.parts
    try:
        raw_index = parts.index("raw")
    except ValueError:
        return None
    for index in range(raw_index + 1, len(parts) - 2):
        if parts[index] == "raw" and re.fullmatch(r"traj_group\d+", parts[index + 1]):
            episode = PurePosixPath(*parts[: index + 3]).as_posix()
            session = PurePosixPath(*parts[:index]).as_posix()
            session_parts = PurePosixPath(session).parts
            task_parts = list(session_parts)
            if task_parts and SESSION_DATE_RE.match(task_parts[-1]):
                task_parts.pop()
            # Keep the recorded directory hierarchy visible rather than claiming
            # a universal task taxonomy across archive generations.
            path_context = PurePosixPath(*task_parts[-3:]).as_posix()
            source_family = session_parts[1] if len(session_parts) > 1 else "UNKNOWN"
            return episode, session, f"{source_family}/{path_context}"
    return None


def _file_role(member_name: str) -> tuple[str, int | None] | None:
    path = PurePosixPath(member_name)
    if path.name in {"obs_dict.pkl", "policy_out.pkl", "lang.txt"}:
        return path.name, None
    if len(path.parts) >= 2 and path.parts[-2] == "images0":
        match = FRAME_RE.match(path.name)
        if match:
            return "frame", int(match.group(1))
    return None


def audit_index(index_path: Path, expected_entries: int | None = None) -> dict[str, Any]:
    digest = hashlib.sha256()
    with index_path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)

    episodes: dict[str, dict[str, Any]] = {}
    entry_count = 0
    with (
        index_path.open("rb") as source,
        mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        offset = 0
        while offset < len(data):
            member, offset = _member_fields(data, offset)
            entry_count += 1
            located = _episode_and_session(member["name"])
            role = _file_role(member["name"])
            if located is None or role is None:
                continue
            episode_path, session_path, path_context = located
            episode = episodes.setdefault(
                episode_path,
                {
                    "episode": episode_path,
                    "session": session_path,
                    "path_context": path_context,
                    "members": {},
                    "frame_numbers": [],
                    "frames": [],
                    "frame_bytes_compressed": 0,
                    "frame_bytes_uncompressed": 0,
                },
            )
            role_name, frame_number = role
            compact_member = {
                "name": member["name"],
                "crc32": member["crc32"],
                "compressed_bytes": member["compressed_bytes"],
                "uncompressed_bytes": member["uncompressed_bytes"],
                "local_header_offset": member["local_header_offset"],
                "compression_method": member["compression_method"],
            }
            if role_name == "frame":
                episode["frame_numbers"].append(frame_number)
                episode["frame_bytes_compressed"] += member["compressed_bytes"]
                episode["frame_bytes_uncompressed"] += member["uncompressed_bytes"]
            else:
                episode["members"][role_name] = compact_member
        if offset != len(data):
            raise ValueError(f"parsed {offset} bytes, expected {len(data)}")

    if expected_entries is not None and entry_count != expected_entries:
        raise ValueError(f"entry count {entry_count} != expected {expected_entries}")

    for episode in episodes.values():
        frame_numbers = sorted(episode.pop("frame_numbers"))
        episode["frame_count"] = len(frame_numbers)
        selected_positions = sorted({0, len(frame_numbers) // 2, len(frame_numbers) - 1})
        episode["_frame_targets"] = (
            {frame_numbers[position] for position in selected_positions} if frame_numbers else set()
        )

    # Keep only first, median and last frames in memory. A second index pass
    # avoids retaining millions of individual image records from the 411 GB ZIP.
    with (
        index_path.open("rb") as source,
        mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        offset = 0
        while offset < len(data):
            member, offset = _member_fields(data, offset)
            role = _file_role(member["name"])
            if role is None or role[0] != "frame":
                continue
            located = _episode_and_session(member["name"])
            if located is None:
                continue
            episode_path, _session_path, _path_context = located
            episode = episodes.get(episode_path)
            if episode is None or role[1] not in episode["_frame_targets"]:
                continue
            episode["frames"].append(
                {
                    "name": member["name"],
                    "crc32": member["crc32"],
                    "compressed_bytes": member["compressed_bytes"],
                    "uncompressed_bytes": member["uncompressed_bytes"],
                    "local_header_offset": member["local_header_offset"],
                    "compression_method": member["compression_method"],
                    "frame_number": role[1],
                }
            )

    session_counts: Counter[str] = Counter()
    path_context_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    member_presence: Counter[str] = Counter()
    frame_counts: list[int] = []
    episode_sizes: dict[str, list[int]] = defaultdict(list)
    episode_rows: list[dict[str, Any]] = []
    for episode in episodes.values():
        episode["frames"] = sorted(episode["frames"], key=lambda row: row["frame_number"])
        episode.pop("_frame_targets")
        session_counts[episode["session"]] += 1
        path_context_counts[episode["path_context"]] += 1
        source_family = episode["session"].split("/")[1]
        source_counts[source_family] += 1
        for required_name in ("lang.txt", "obs_dict.pkl", "policy_out.pkl"):
            if required_name in episode["members"]:
                member_presence[required_name] += 1
                episode_sizes[required_name].append(
                    episode["members"][required_name]["compressed_bytes"]
                )
        frame_counts.append(episode["frame_count"])
        episode_rows.append(episode)

    task_rows = [
        {"path_context": key, "episodes": count} for key, count in path_context_counts.most_common()
    ]
    report = {
        "schema": "bridgedata-demo-index-audit-v1",
        "central_directory_path": str(index_path),
        "central_directory_sha256": digest.hexdigest(),
        "central_directory_bytes": index_path.stat().st_size,
        "central_directory_entries": entry_count,
        "episodes_with_indexed_payloads": len(episodes),
        "unique_collection_sessions": len(session_counts),
        "source_family_episode_counts": dict(source_counts.most_common()),
        "session_group_episode_counts": {
            "min": min(session_counts.values(), default=0),
            "median": statistics.median(session_counts.values()) if session_counts else 0,
            "max": max(session_counts.values(), default=0),
        },
        "required_member_presence": dict(member_presence),
        "required_member_presence_rates": {
            name: member_presence[name] / len(episodes) if episodes else 0
            for name in ("lang.txt", "obs_dict.pkl", "policy_out.pkl")
        },
        "compressed_size_median_bytes": {
            name: statistics.median(values) if values else 0
            for name, values in episode_sizes.items()
        },
        "frames_per_episode": {
            "min": min(frame_counts, default=0),
            "median": statistics.median(frame_counts) if frame_counts else 0,
            "max": max(frame_counts, default=0),
            "episodes_with_zero_frames": sum(value == 0 for value in frame_counts),
        },
        "path_context_episode_counts": task_rows,
        "episodes": sorted(episode_rows, key=lambda row: row["episode"]),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("central_directory", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--expected-entries", type=int)
    args = parser.parse_args()
    report = audit_index(args.central_directory, args.expected_entries)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    printable = {
        key: value
        for key, value in report.items()
        if key not in {"episodes", "path_context_episode_counts"}
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
