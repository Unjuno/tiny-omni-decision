"""Fetch bounded media/pickles for a frozen BridgeData RSS review plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from scripts.audit_bridgedata_demo_index import _episode_and_session, _file_role, _member_fields
from scripts.audit_bridgedata_language_content import fetch_ranges
from scripts.audit_bridgedata_rss_payloads import (
    RestrictedNumpyUnpickler,
    decompress_payload,
    parse_local_header,
    validate_trajectory,
)

MAX_ITEMS = 2_000
MAX_COMPRESSED_BYTES = 512 * 1024 * 1024
MAX_MEMBER_UNCOMPRESSED_BYTES = 8 * 1024 * 1024


def validate_review_plan(plan: dict[str, Any], receipt: dict[str, Any]) -> None:
    if plan.get("schema") != "bridgedata-rss-single-line-review-plan-v1":
        raise ValueError("unexpected review plan schema")
    if plan.get("source", {}).get("central_directory_sha256") != receipt.get(
        "central_directory_sha256"
    ):
        raise ValueError("plan and pinned archive central-directory hashes differ")
    selected = plan.get("selected")
    if not isinstance(selected, list) or len(selected) != plan.get("sample_count"):
        raise ValueError("review plan sample_count does not match selected rows")
    sessions: set[str] = set()
    instruction_hashes: set[str] = set()
    episodes: set[str] = set()
    for row in selected:
        if not row["episode"].startswith("raw/rss/toykitchen6/"):
            raise ValueError("review plan contains an episode outside toykitchen6")
        if row["session"] in sessions or row["normalized_instruction_hash"] in instruction_hashes:
            raise ValueError("review plan contains duplicate session or normalized instruction")
        if row["episode"] in episodes:
            raise ValueError("review plan contains a duplicate episode")
        sessions.add(row["session"])
        instruction_hashes.add(row["normalized_instruction_hash"])
        episodes.add(row["episode"])


def collect_members(
    central_directory: Path, selected: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    sample_by_episode = {row["episode"]: row["sample_id"] for row in selected}
    items: list[dict[str, Any]] = []
    frame_counts: Counter[str] = Counter()
    member_kinds: dict[str, set[str]] = defaultdict(set)
    with central_directory.open("rb") as source, mmap.mmap(
        source.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:
        data_length = len(data)
        offset = 0
        while offset < data_length:
            member, offset = _member_fields(data, offset)
            located = _episode_and_session(member["name"])
            role = _file_role(member["name"])
            if located is None or role is None or located[0] not in sample_by_episode:
                continue
            sample_id = sample_by_episode[located[0]]
            if role[0] == "frame":
                kind = f"frame_{role[1]}"
                frame_counts[sample_id] += 1
            elif role[0] in {"lang.txt", "obs_dict.pkl", "policy_out.pkl"}:
                kind = role[0]
            else:
                continue
            member["sample_id"] = sample_id
            member["kind"] = kind
            items.append(member)
            member_kinds[sample_id].add(kind)
    if offset != data_length:
        raise ValueError("central-directory scan ended at an unexpected offset")
    expected_kinds = {"lang.txt", "obs_dict.pkl", "policy_out.pkl"}
    for row in selected:
        sample_id = row["sample_id"]
        if not expected_kinds <= member_kinds[sample_id]:
            raise ValueError(f"required payload member missing for {sample_id}")
        if frame_counts[sample_id] != row["frame_count"]:
            raise ValueError(f"frame count changed for {sample_id}")
    if len(items) > MAX_ITEMS:
        raise ValueError(f"sample requires {len(items)} members; cap is {MAX_ITEMS}")
    compressed_total = sum(row["compressed_bytes"] for row in items)
    if compressed_total > MAX_COMPRESSED_BYTES:
        raise ValueError("review sample exceeds the configured compressed-byte cap")
    if any(row["uncompressed_bytes"] > MAX_MEMBER_UNCOMPRESSED_BYTES for row in items):
        raise ValueError("review sample has a member over the configured expansion cap")
    return items


def fetch_review_payload(
    plan_path: Path,
    central_directory: Path,
    receipt_path: Path,
    output_dir: Path,
    *,
    batch_size: int = 128,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to reuse output directory: {output_dir}")
    if not 1 <= batch_size <= 192:
        raise ValueError("batch_size must be between 1 and 192")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_review_plan(plan, receipt)
    cd_hash = hashlib.sha256(central_directory.read_bytes()).hexdigest()
    if cd_hash != receipt["central_directory_sha256"]:
        raise ValueError("central-directory bytes do not match the pinned receipt")
    items = collect_members(central_directory, plan["selected"])
    compressed_total = sum(row["compressed_bytes"] for row in items)
    expanded_total = sum(row["uncompressed_bytes"] for row in items)
    if shutil.disk_usage(output_dir.anchor).free < expanded_total + 2 * 1024**3:
        raise OSError("insufficient disk reserve for bounded review payload")
    output_dir.mkdir(parents=True)

    headers: dict[int, dict[str, int]] = {}
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        ranges = [
            (
                row["local_header_offset"],
                min(row["local_header_offset"] + 511, receipt["archive_size_bytes"] - 1),
            )
            for row in batch
        ]
        blocks = fetch_ranges(
            ranges,
            url=receipt["archive_url"],
            etag=receipt["archive_etag"],
            archive_bytes=receipt["archive_size_bytes"],
        )
        for row in batch:
            headers[row["local_header_offset"]] = parse_local_header(
                blocks[row["local_header_offset"]], row["name"], row["compression_method"]
            )

    sample_payloads: dict[str, dict[str, Any]] = defaultdict(dict)
    frame_hashes: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        ranges = [
            (
                row["local_header_offset"] + headers[row["local_header_offset"]]["header_bytes"],
                row["local_header_offset"]
                + headers[row["local_header_offset"]]["header_bytes"]
                + row["compressed_bytes"]
                - 1,
            )
            for row in batch
        ]
        blocks = fetch_ranges(
            ranges,
            url=receipt["archive_url"],
            etag=receipt["archive_etag"],
            archive_bytes=receipt["archive_size_bytes"],
        )
        for row, (payload_start, _) in zip(batch, ranges, strict=True):
            payload = decompress_payload(blocks[payload_start], row)
            if row["kind"].startswith("frame_"):
                path = output_dir / "frames" / row["sample_id"] / f"{row['kind']}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                with Image.open(path) as image:
                    image.verify()
                frame_hashes.append(
                    {
                        "sample_id": row["sample_id"],
                        "frame_number": int(row["kind"].removeprefix("frame_")),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "bytes": len(payload),
                    }
                )
            elif row["kind"] == "lang.txt":
                sample_payloads[row["sample_id"]]["instruction"] = payload.decode(
                    "utf-8-sig", errors="strict"
                )
            else:
                path = output_dir / "pickles" / row["sample_id"] / row["kind"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                sample_payloads[row["sample_id"]][row["kind"]] = path

    samples: list[dict[str, Any]] = []
    for row in plan["selected"]:
        payloads = sample_payloads[row["sample_id"]]
        observation = payloads["obs_dict.pkl"].read_bytes()
        actions = payloads["policy_out.pkl"].read_bytes()
        metrics = validate_trajectory(observation, actions)
        # The restricted unpickler is rerun here as an independent allowlist check.
        RestrictedNumpyUnpickler(__import__("io").BytesIO(observation)).load()
        samples.append(
            {
                "sample_id": row["sample_id"],
                "episode": row["episode"],
                "session": row["session"],
                "frame_count": row["frame_count"],
                "normalized_instruction_hash": row["normalized_instruction_hash"],
                "instruction": payloads["instruction"],
                "trajectory_validation": metrics,
            }
        )
    result = {
        "schema": "bridgedata-rss-single-line-review-payload-v1",
        "status": "PASS_STRUCTURE_CRC_UTF8_IMAGE_DECODE",
        "source": {
            "archive_url": receipt["archive_url"],
            "archive_etag": receipt["archive_etag"],
            "central_directory_sha256": receipt["central_directory_sha256"],
            "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        },
        "sample_count": len(samples),
        "unique_sessions": len({row["session"] for row in samples}),
        "compressed_bytes": compressed_total,
        "uncompressed_bytes": expanded_total,
        "decoded_frames": len(frame_hashes),
        "samples": samples,
        "frame_hashes": frame_hashes,
        "training_performed": False,
        "interpretation": (
            "Structural data review only; not clean-label certification or model evaluation."
        ),
    }
    result_path = output_dir / "sample-audit.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["sample_audit_sha256"] = hashlib.sha256(result_path.read_bytes()).hexdigest()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_plan", type=Path)
    parser.add_argument("central_directory", type=Path)
    parser.add_argument("download_receipt", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    result = fetch_review_payload(
        args.sample_plan, args.central_directory, args.download_receipt, args.output_dir
    )
    print(json.dumps({k: result[k] for k in (
        "status", "sample_count", "unique_sessions", "compressed_bytes",
        "uncompressed_bytes", "decoded_frames", "sample_audit_sha256",
    )}, indent=2))


if __name__ == "__main__":
    main()
