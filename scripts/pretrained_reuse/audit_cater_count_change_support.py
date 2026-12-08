"""Audit exact multi-time CATER count labels on pinned TRAIN shards only."""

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

from scripts.pretrained_reuse.audit_cater_mask_tfrecord import (
    GCS_OBJECT_URL,
    MAX_SHARD_BYTES,
    READ_CHUNK_BYTES,
    _parse_tfrecord_buffer,
    parse_example,
)
from tiny_omni_decision.cater_count_change import (
    FIRST_AUDITED_FRAME,
    LAST_AUDITED_FRAME,
    count_change_over_horizons,
    next_count_change_targets,
    visible_foreground_counts,
)

SOURCE_REVISION = (
    "google-deepmind/multi_object_datasets@"
    "a32c3bcbb4c75cb7243894d45fb6f226cd906f65"
)
PREFIT_SUPPORT_SHARDS = (0, 50, 99)
TARGET_LABELS = {-1: "decrease", 0: "unchanged", 1: "increase"}
ORIGIN_FRAME = 17
HORIZONS = (1, 2, 4, 7)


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
        url, headers={"User-Agent": "tiny-omni-decision-count-change-audit/1"}
    )
    response_md5 = hashlib.md5()
    response_sha256 = hashlib.sha256()
    response_bytes = 0
    decoder = zlib.decompressobj()
    buffer = bytearray()
    ids_in_order: list[str] = []
    current_count = [Counter() for _ in range(FIRST_AUDITED_FRAME, LAST_AUDITED_FRAME + 1)]
    next_count = [Counter() for _ in range(FIRST_AUDITED_FRAME, LAST_AUDITED_FRAME + 1)]
    direction_rows = [Counter() for _ in range(FIRST_AUDITED_FRAME, LAST_AUDITED_FRAME)]
    direction_video_sets = [
        {label: set() for label in TARGET_LABELS}
        for _ in range(FIRST_AUDITED_FRAME, LAST_AUDITED_FRAME)
    ]
    union_direction_videos = {label: set() for label in TARGET_LABELS}
    horizon_rows = [Counter() for _ in HORIZONS]
    horizon_video_sets = [{label: set() for label in TARGET_LABELS} for _ in HORIZONS]

    def consume(record: bytes) -> None:
        example = parse_example(record)
        video_id = hashlib.sha256(example["image"]).hexdigest()
        ids_in_order.append(video_id)
        counts = visible_foreground_counts(example["mask"])
        directions = next_count_change_targets(
            counts,
            first_frame=FIRST_AUDITED_FRAME,
            last_frame=LAST_AUDITED_FRAME,
        )
        horizon_directions = count_change_over_horizons(
            counts, origin_frame=ORIGIN_FRAME, horizons=HORIZONS
        )
        for offset, frame in enumerate(range(FIRST_AUDITED_FRAME, LAST_AUDITED_FRAME + 1)):
            current_count[offset][str(counts[frame])] += 1
            next_count[offset][str(counts[frame + 1])] += 1
        for offset, target in enumerate(directions):
            direction_rows[offset][str(target)] += 1
            direction_video_sets[offset][target].add(video_id)
            union_direction_videos[target].add(video_id)
        for offset, target in enumerate(horizon_directions):
            horizon_rows[offset][str(target)] += 1
            horizon_video_sets[offset][target].add(video_id)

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
            records, consumed = _parse_tfrecord_buffer(buffer, verify_crc=True)
            for record in records:
                consume(record)
            if consumed:
                del buffer[:consumed]

    buffer.extend(decoder.flush())
    records, consumed = _parse_tfrecord_buffer(buffer, final=True, verify_crc=True)
    for record in records:
        consume(record)
    if buffer[consumed:]:
        raise ValueError("unparsed TFRecord bytes remain")
    if not decoder.eof or response_bytes != size:
        raise ValueError("pinned zlib stream or object size is incomplete")
    actual_md5 = base64.b64encode(response_md5.digest()).decode("ascii")
    if actual_md5 != item["md5Hash"]:
        raise ValueError("pinned GCS MD5 mismatch")
    if len(set(ids_in_order)) != len(ids_in_order):
        raise ValueError("duplicate exact video hashes within shard")

    return {
        "compressed_bytes": response_bytes,
        "compressed_sha256": response_sha256.hexdigest(),
        "compressed_md5_base64": actual_md5,
        "crc32c_verified": True,
        "records": len(ids_in_order),
        "ordered_video_ids_sha256": hashlib.sha256(
            "\n".join(ids_in_order).encode("ascii")
        ).hexdigest(),
        "current_count_by_frame": {
            str(frame): dict(sorted(current_count[frame - FIRST_AUDITED_FRAME].items()))
            for frame in range(FIRST_AUDITED_FRAME, LAST_AUDITED_FRAME + 1)
        },
        "next_count_by_target_frame": {
            str(frame + 1): dict(sorted(next_count[frame - FIRST_AUDITED_FRAME].items()))
            for frame in range(FIRST_AUDITED_FRAME, LAST_AUDITED_FRAME)
        },
        "count_change_direction_by_transition": [
            {
                "transition": [frame, frame + 1],
                "rows": dict(sorted(direction_rows[frame - FIRST_AUDITED_FRAME].items())),
                "unique_video_groups": {
                    TARGET_LABELS[label]: len(
                        direction_video_sets[frame - FIRST_AUDITED_FRAME][label]
                    )
                    for label in sorted(TARGET_LABELS)
                },
            }
            for frame in range(FIRST_AUDITED_FRAME, LAST_AUDITED_FRAME)
        ],
        "unique_video_groups_with_any_direction": {
            TARGET_LABELS[label]: len(union_direction_videos[label])
            for label in sorted(TARGET_LABELS)
        },
        "fixed_origin_horizons": [
            {
                "origin_frame": ORIGIN_FRAME,
                "target_frame": ORIGIN_FRAME + horizon,
                "horizon_frames": horizon,
                "rows": dict(sorted(horizon_rows[index].items())),
                "unique_video_groups": {
                    TARGET_LABELS[label]: len(horizon_video_sets[index][label])
                    for label in sorted(TARGET_LABELS)
                },
            }
            for index, horizon in enumerate(HORIZONS)
        ],
        "unique_video_hashes": len(ids_in_order),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--run-id", required=True, help="Unique receipt ID, including the attempt number."
    )
    parser.add_argument(
        "--shard-indexes", nargs="+", type=int, default=list(PREFIT_SUPPORT_SHARDS)
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new file; prior receipts are never overwritten")
    inventory_bytes = args.inventory.read_bytes()
    inventory = json.loads(inventory_bytes)
    if inventory["source_revision"] != SOURCE_REVISION:
        parser.error("inventory source revision differs from the pinned audit source")
    shard_indexes = sorted(set(args.shard_indexes))
    if len(shard_indexes) != len(args.shard_indexes):
        parser.error("duplicate TRAIN shard indexes are not allowed")
    if any(index < 0 or index >= len(inventory["train_shards"]) for index in shard_indexes):
        parser.error("each index must refer to a pinned TRAIN shard")
    if not set(shard_indexes).issubset(PREFIT_SUPPORT_SHARDS):
        parser.error("prefit support is restricted to already-exposed TRAIN shards 0, 50, 99")

    shards = []
    for index in shard_indexes:
        entry = inventory["train_shards"][index]
        result = audit_train_shard(entry)
        result["shard_index"] = index
        result["pinned_object"] = {
            "name": entry["name"],
            "generation": entry["generation"],
            "size": entry["size"],
            "md5Hash": entry["md5Hash"],
        }
        shards.append(result)
        print(f"Audited pinned TRAIN shard {index}", flush=True)

    output = {
        "schema_version": 1,
        "id": args.run_id,
        "status": "TRAIN_ONLY_PREFIT_SUPPORT_SCREEN",
        "created_utc": datetime.now(UTC).isoformat(),
        "source_revision": SOURCE_REVISION,
        "inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest(),
        "audit_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "label_code_sha256": hashlib.sha256(
            Path("src/tiny_omni_decision/cater_count_change.py").read_bytes()
        ).hexdigest(),
        "shard_indexes": shard_indexes,
        "training_only_shards_forced_into_training_split": True,
        "raw_media_persisted": False,
        "gpu_used": False,
        "validation_test_or_sealed_audit_loaded": False,
        "interpretation": (
            "Correlated transition rows are not independent examples; the video is the group unit."
        ),
        "adaptive_follow_up": (
            "After attempt-01 showed >94% unchanged in every adjacent transition, "
            "measure predeclared longer fixed-origin horizons 1, 2, 4, and 7 on TRAIN only."
        ),
        "shards": shards,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
