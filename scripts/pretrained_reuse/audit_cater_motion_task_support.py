"""Audit derived CATER motion-label support on pinned TRAIN shards only."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import urllib.parse
import urllib.request
import zlib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_cater_mask_tfrecord import (
    GCS_OBJECT_URL,
    MAX_SHARD_BYTES,
    READ_CHUNK_BYTES,
    _parse_tfrecord_buffer,
    parse_example,
)
from tiny_omni_decision.cater_motion_task import FRAME_WINDOWS, build_motion_window_targets


def audit_train_shard(item: dict[str, str]) -> dict[str, Any]:
    size = int(item["size"])
    if size > MAX_SHARD_BYTES:
        raise ValueError("pinned shard exceeds audit memory bound")
    url = (
        GCS_OBJECT_URL
        + urllib.parse.quote(item["name"], safe="")
        + "?alt=media&generation="
        + urllib.parse.quote(item["generation"], safe="")
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-omni-decision-motion-label-audit/1"}
    )
    response_md5 = hashlib.md5()
    response_sha256 = hashlib.sha256()
    response_bytes = 0
    decoder = zlib.decompressobj()
    buffer = bytearray()
    records = 0
    label_counts = [Counter() for _ in FRAME_WINDOWS]
    transition_counts = [Counter() for _ in FRAME_WINDOWS]
    object_count_by_frame = [Counter() for _ in range(33)]
    initial_states: set[str] = set()
    videos: set[str] = set()

    def consume(record: bytes) -> None:
        nonlocal records
        example = parse_example(record)
        labels = build_motion_window_targets(example["mask"], example["object_positions"])
        masks = np.frombuffer(example["mask"], dtype=np.uint8).reshape(33, 11, 64, 64)
        visible_objects = np.any(masks[:, 1:] != 0, axis=(-1, -2))
        for frame, count in enumerate(visible_objects.sum(axis=1).tolist()):
            object_count_by_frame[frame][str(count)] += 1
        initial = hashlib.sha256()
        initial.update(example["image"][: 64 * 64 * 3])
        initial.update(example["mask"][: 11 * 64 * 64])
        initial_states.add(initial.hexdigest())
        videos.add(hashlib.sha256(example["image"]).hexdigest())
        for index, label in enumerate(labels):
            label_counts[index][str(label["target"])] += 1
            transition_counts[index]["examples_with_observed_transitions"] += int(
                label["valid_object_transitions"] > 0
            )
            transition_counts[index]["valid_object_transitions"] += label[
                "valid_object_transitions"
            ]
        records += 1

    with urllib.request.urlopen(request, timeout=90) as response:
        while True:
            chunk = response.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            response_bytes += len(chunk)
            if response_bytes > size:
                raise ValueError("download exceeded pinned shard size")
            response_md5.update(chunk)
            response_sha256.update(chunk)
            buffer.extend(decoder.decompress(chunk))
            parsed, consumed = _parse_tfrecord_buffer(buffer, verify_crc=True)
            for record in parsed:
                consume(record)
            if consumed:
                del buffer[:consumed]

    buffer.extend(decoder.flush())
    parsed, consumed = _parse_tfrecord_buffer(buffer, final=True, verify_crc=True)
    for record in parsed:
        consume(record)
    if buffer[consumed:]:
        raise ValueError("unparsed TFRecord bytes remain")
    if not decoder.eof:
        raise ValueError("truncated zlib stream")
    if response_bytes != size:
        raise ValueError("downloaded size differs from pinned metadata")
    actual_md5 = base64.b64encode(response_md5.digest()).decode("ascii")
    if actual_md5 != item["md5Hash"]:
        raise ValueError("pinned GCS MD5 mismatch")

    return {
        "pinned_object": item,
        "compressed_bytes": response_bytes,
        "compressed_sha256": response_sha256.hexdigest(),
        "compressed_md5_base64": actual_md5,
        "crc32c_verified": True,
        "records": records,
        "unique_initial_state_groups": len(initial_states),
        "unique_video_hashes": len(videos),
        "_initial_state_hashes": sorted(initial_states),
        "_video_hashes": sorted(videos),
        "windows": [
            {
                "window": list(FRAME_WINDOWS[index]),
                "no": label_counts[index]["0"],
                "yes": label_counts[index]["1"],
                **transition_counts[index],
            }
            for index in range(len(FRAME_WINDOWS))
        ],
        "visible_object_count_at_frame_16": dict(sorted(object_count_by_frame[16].items())),
        "visible_object_count_support_by_frame": [
            dict(sorted(counts.items())) for counts in object_count_by_frame
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-indexes", nargs="+", type=int, required=True)
    args = parser.parse_args()
    inventory_bytes = args.inventory.read_bytes()
    inventory = json.loads(inventory_bytes)
    shard_indexes = sorted(set(args.shard_indexes))
    if len(shard_indexes) != len(args.shard_indexes):
        parser.error("duplicate TRAIN shard indexes are not allowed")
    if any(index < 0 or index >= len(inventory["train_shards"]) for index in shard_indexes):
        parser.error("every index must refer to an inventory TRAIN shard")

    results = []
    for index in shard_indexes:
        result = audit_train_shard(inventory["train_shards"][index])
        result["shard_index"] = index
        results.append(result)
        print(f"Audited pinned TRAIN shard {index}", flush=True)

    totals = [Counter() for _ in FRAME_WINDOWS]
    all_initial_states: set[str] = set()
    all_videos: set[str] = set()
    total_records = sum(shard["records"] for shard in results)
    for shard in results:
        all_initial_states.update(shard.pop("_initial_state_hashes"))
        all_videos.update(shard.pop("_video_hashes"))
        for index, window in enumerate(shard["windows"]):
            totals[index]["no"] += window["no"]
            totals[index]["yes"] += window["yes"]
            totals[index]["examples_with_observed_transitions"] += window[
                "examples_with_observed_transitions"
            ]
    receipt = {
        "schema_version": 1,
        "status": "PASS_PINNED_TRAIN_TASK_SUPPORT_AUDIT",
        "created_utc": datetime.now(UTC).isoformat(),
        "source_revision": inventory["source_revision"],
        "inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest(),
        "audit_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shard_indexes": shard_indexes,
        "records": sum(shard["records"] for shard in results),
        "unique_video_hashes": len(all_videos),
        "unique_initial_state_groups": len(all_initial_states),
        "cross_shard_video_hash_duplicate_rows": total_records - len(all_videos),
        "cross_shard_initial_state_duplicate_rows": total_records - len(all_initial_states),
        "windows": [
            {"window": list(FRAME_WINDOWS[index]), **totals[index]}
            for index in range(len(FRAME_WINDOWS))
        ],
        "shards": results,
        "raw_data_persisted": False,
        "gpu_used": False,
        "validation_or_test_payload_accessed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
