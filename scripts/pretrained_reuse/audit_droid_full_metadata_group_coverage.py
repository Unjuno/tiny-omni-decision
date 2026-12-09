"""Audit pinned DROID success metadata for source-group split feasibility.

Only generation-pinned metadata JSON objects are fetched. Video, trajectories,
actions, validation data and model artifacts are never loaded. Persisted rows
contain salted hashes and numeric integrity/support fields only; raw identity
and task strings are discarded.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import statistics
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SOURCE_PREFIX = "gs://gresearch/robotics/droid_raw/1.0.1/"
SOURCE_INDEX_SHA256 = "ea7b6ed83d97c1ece0b330b9337a4cc226aa076a26ac934bbb472d0c25b9079b"
EXPECTED_SUCCESS_OBJECTS = 59_740
EXPECTED_TOTAL_OBJECTS = 74_896
HASH_DOMAIN = "tiny-omni-droid-group-audit-v1"
GCS_OBJECT_URL = "https://storage.googleapis.com/storage/v1/b/gresearch/o/"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(namespace: str, values: list[Any]) -> str:
    material = f"{HASH_DOMAIN}\0{namespace}\0{_canonical(values)}".encode()
    return hashlib.sha256(material).hexdigest()


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        normalized = unicodedata.normalize("NFKC", value).strip()
        return normalized or None
    if isinstance(value, (int, float, bool)):
        return str(value)
    return None


def _normalized_task_hash(value: Any) -> str | None:
    task = _text(value)
    if task is None:
        return None
    task = " ".join(task.casefold().split())
    return _digest("task", [task])


def summarize_metadata(item: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Return only integrity facts and domain-separated hashes, never raw IDs."""
    identity_fields = ("lab", "robot_serial", "building", "scene_id", "user_id", "uuid")
    values = {field: _text(payload.get(field)) for field in identity_fields}
    present = {field: value is not None for field, value in values.items()}
    complete = all(present.values())

    site_hash = (
        _digest("lab-building", [values["lab"], values["building"]])
        if values["lab"] is not None and values["building"] is not None
        else None
    )
    robot_building_hash = (
        _digest(
            "lab-robot-building",
            [values["lab"], values["robot_serial"], values["building"]],
        )
        if all(values[field] is not None for field in ("lab", "robot_serial", "building"))
        else None
    )
    scene_hash = (
        _digest(
            "scene-key",
            [values[field] for field in ("lab", "robot_serial", "building", "scene_id")],
        )
        if all(
            values[field] is not None for field in ("lab", "robot_serial", "building", "scene_id")
        )
        else None
    )
    user_hash = _digest("user", [values["user_id"]]) if values["user_id"] is not None else None
    robot_hash = (
        _digest("robot", [values["lab"], values["robot_serial"]])
        if values["lab"] is not None and values["robot_serial"] is not None
        else None
    )

    path_parts = item["name"].split("/")
    path_lab = path_parts[3] if len(path_parts) > 3 else None
    metadata_lab = values["lab"]
    path_lab_matches = (
        unicodedata.normalize("NFKC", path_lab).casefold()
        == unicodedata.normalize("NFKC", metadata_lab).casefold()
        if path_lab is not None and metadata_lab is not None
        else False
    )
    trajectory_length = payload.get("trajectory_length")
    try:
        trajectory_length_value = float(trajectory_length)
    except (TypeError, ValueError):
        trajectory_length_value = None
    success = payload.get("success") is True
    object_key_hash = _digest("object", [item["name"], item["generation"]])

    return {
        "object_key_sha256": object_key_hash,
        "generation": str(item["generation"]),
        "listed_size": int(item["size"]),
        "listed_md5_base64": item["md5Hash"],
        "metadata_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "metadata_payload_sha256": None,
        "identity_fields_present": present,
        "identity_fields_complete": complete,
        "site_group_sha256": site_hash,
        "robot_building_group_sha256": robot_building_hash,
        "scene_key_sha256": scene_hash,
        "user_group_sha256": user_hash,
        "robot_group_sha256": robot_hash,
        "task_sha256": _normalized_task_hash(payload.get("current_task")),
        "success_true": success,
        "trajectory_length_positive": (
            trajectory_length_value is not None and trajectory_length_value > 0
        ),
        "trajectory_length": trajectory_length_value,
        "path_lab_matches_metadata": path_lab_matches,
    }


def _fetch_metadata(item: dict[str, Any]) -> tuple[dict[str, Any], int]:
    url = (
        GCS_OBJECT_URL
        + urllib.parse.quote(item["name"], safe="")
        + "?alt=media&generation="
        + urllib.parse.quote(str(item["generation"]), safe="")
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-omni-decision-droid-metadata-group-audit/1"}
    )
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = response.read()
            if len(data) != int(item["size"]):
                raise ValueError("listed metadata size mismatch")
            actual_md5 = base64.b64encode(hashlib.md5(data).digest()).decode("ascii")
            if actual_md5 != item["md5Hash"]:
                raise ValueError("listed GCS metadata MD5 mismatch")
            payload = json.loads(data)
            if not isinstance(payload, dict):
                raise ValueError("metadata JSON root is not an object")
            record = summarize_metadata(item, payload)
            record["metadata_payload_sha256"] = hashlib.sha256(data).hexdigest()
            return record, len(data)
        except Exception as error:  # bounded retry for transient public GCS errors
            last_error = error
            if attempt < 3:
                time.sleep(0.25 * (attempt + 1))
    raise RuntimeError(f"metadata request failed after retries: {type(last_error).__name__}")


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def find(self, value: str) -> str:
        parent = self.parent.setdefault(value, value)
        self.rank.setdefault(value, 0)
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def _component_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Connect records sharing site, robot, scene, or collector identities."""
    union_find = _UnionFind()
    row_nodes: list[list[str]] = []
    for record in records:
        nodes = [
            f"site:{record['site_group_sha256']}" if record["site_group_sha256"] else None,
            f"robot-building:{record['robot_building_group_sha256']}"
            if record["robot_building_group_sha256"]
            else None,
            f"scene:{record['scene_key_sha256']}" if record["scene_key_sha256"] else None,
            f"user:{record['user_group_sha256']}" if record["user_group_sha256"] else None,
            f"robot:{record['robot_group_sha256']}" if record["robot_group_sha256"] else None,
        ]
        present = [node for node in nodes if node is not None]
        for node in present[1:]:
            union_find.union(present[0], node)
        row_nodes.append(present)

    component_rows: Counter[str] = Counter()
    task_components: dict[str, set[str]] = defaultdict(set)
    for record, nodes in zip(records, row_nodes, strict=True):
        if not nodes:
            continue
        root = union_find.find(nodes[0])
        component_rows[root] += 1
        task_hash = record["task_sha256"]
        if task_hash:
            task_components[task_hash].add(root)

    sizes = sorted(component_rows.values())
    if not sizes:
        return {
            "connected_component_count": 0,
            "component_size_min": None,
            "component_size_median": None,
            "component_size_p95": None,
            "component_size_max": None,
            "largest_component_share": None,
            "task_component_support": {},
        }
    p95_index = min(len(sizes) - 1, int(0.95 * (len(sizes) - 1)))
    return {
        "connected_component_count": len(sizes),
        "component_size_min": sizes[0],
        "component_size_median": statistics.median(sizes),
        "component_size_p95": sizes[p95_index],
        "component_size_max": sizes[-1],
        "largest_component_share": sizes[-1] / sum(sizes),
        "task_component_support": {
            task_hash: len(components) for task_hash, components in sorted(task_components.items())
        },
    }


def build_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    field_counts = Counter()
    counts = Counter()
    groups: dict[str, Counter[str]] = {
        key: Counter()
        for key in (
            "site_group_sha256",
            "robot_building_group_sha256",
            "scene_key_sha256",
            "user_group_sha256",
            "robot_group_sha256",
        )
    }
    task_counts: Counter[str] = Counter()
    lengths: list[float] = []
    for record in records:
        counts["records"] += 1
        counts["identity_fields_complete"] += int(record["identity_fields_complete"])
        counts["success_true"] += int(record["success_true"])
        counts["trajectory_length_positive"] += int(record["trajectory_length_positive"])
        counts["path_lab_matches_metadata"] += int(record["path_lab_matches_metadata"])
        for field, present in record["identity_fields_present"].items():
            field_counts[field] += int(present)
        for group_field, group_counts in groups.items():
            group_hash = record[group_field]
            if group_hash:
                group_counts[group_hash] += 1
        if record["task_sha256"]:
            task_counts[record["task_sha256"]] += 1
        if record["trajectory_length"] is not None:
            lengths.append(record["trajectory_length"])

    group_sizes = {
        name: {
            "unique_groups": len(values),
            "largest_group_rows": max(values.values(), default=0),
            "median_group_rows": statistics.median(values.values()) if values else None,
            "groups_with_one_row": sum(size == 1 for size in values.values()),
        }
        for name, values in groups.items()
    }
    return {
        "records": dict(counts),
        "identity_field_counts": dict(field_counts),
        "source_group_dimensions": group_sizes,
        "exact_normalized_task_support": {
            "unique_task_hashes": len(task_counts),
            "largest_task_rows": max(task_counts.values(), default=0),
            "tasks_with_one_row": sum(size == 1 for size in task_counts.values()),
            "task_hash_row_counts": dict(sorted(task_counts.items())),
        },
        "trajectory_length": {
            "records_with_numeric_value": len(lengths),
            "min": min(lengths) if lengths else None,
            "median": statistics.median(lengths) if lengths else None,
            "p95": sorted(lengths)[min(len(lengths) - 1, int(0.95 * (len(lengths) - 1)))]
            if lengths
            else None,
            "max": max(lengths) if lengths else None,
        },
        "conservative_linked_grouping": _component_summary(records),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ordered_payload_digest(records: list[dict[str, Any]]) -> str:
    ordered = sorted(records, key=lambda row: row["object_key_sha256"])
    return hashlib.sha256(
        b"".join(bytes.fromhex(row["metadata_payload_sha256"]) for row in ordered)
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be new or empty; artifacts are never overwritten")
    if not 1 <= args.workers <= 64:
        parser.error("workers must be between 1 and 64")
    index_bytes = args.metadata_index.read_bytes()
    index_sha256 = hashlib.sha256(index_bytes).hexdigest()
    # The checked-in constant is filled from the prior pinned inventory receipt.
    if index_sha256 != SOURCE_INDEX_SHA256:
        parser.error("metadata index SHA-256 differs from the previously audited source inventory")
    objects = [json.loads(line) for line in index_bytes.splitlines() if line]
    if len(objects) != EXPECTED_TOTAL_OBJECTS:
        parser.error("pinned metadata index object count differs from the prior receipt")
    success_items = [item for item in objects if "/success/" in item["name"]]
    if len(success_items) != EXPECTED_SUCCESS_OBJECTS:
        parser.error("pinned success metadata count differs from the prior receipt")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC)
    start_clock = time.perf_counter()
    rows: list[dict[str, Any]] = []
    payload_bytes = 0
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for batch_start in range(0, len(success_items), 512):
            batch = success_items[batch_start : batch_start + 512]
            futures = {executor.submit(_fetch_metadata, item): item for item in batch}
            for future in concurrent.futures.as_completed(futures):
                item = futures[future]
                try:
                    record, byte_count = future.result()
                except Exception as error:
                    errors.append(
                        {
                            "object_key_sha256": _digest(
                                "object", [item["name"], item["generation"]]
                            ),
                            "error_type": type(error).__name__,
                        }
                    )
                    continue
                rows.append(record)
                payload_bytes += byte_count
            completed = min(batch_start + len(batch), len(success_items))
            elapsed = time.perf_counter() - start_clock
            print(
                f"metadata={completed}/{len(success_items)} errors={len(errors)} "
                f"elapsed_s={elapsed:.1f}",
                flush=True,
            )
            if errors:
                state = {
                    "schema_version": 1,
                    "id": args.attempt_id,
                    "status": "INCOMPLETE_METADATA_FETCH_OR_INTEGRITY_FAILURE",
                    "source_prefix": SOURCE_PREFIX,
                    "metadata_index_sha256": index_sha256,
                    "success_objects_expected": len(success_items),
                    "verified_records_before_failure": len(rows),
                    "error_count": len(errors),
                    "errors": errors,
                    "raw_metadata_persisted": False,
                    "media_or_trajectory_accessed": False,
                    "gpu_used": False,
                    "validation_test_sealed_audit_accessed": False,
                }
                (args.output_dir / "run-state.json").write_text(
                    json.dumps(state, indent=2) + "\n", encoding="utf-8"
                )
                return

    rows.sort(key=lambda row: row["object_key_sha256"])
    report = build_summary(rows)
    output_rows = args.output_dir / "hashed-records.jsonl"
    with output_rows.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    finished = datetime.now(UTC)
    elapsed = time.perf_counter() - start_clock
    result = {
        "schema_version": 1,
        "id": args.attempt_id,
        "status": "PASS_GENERATION_PINNED_METADATA_GROUP_CENSUS",
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "source": {
            "prefix": SOURCE_PREFIX,
            "metadata_index_sha256": index_sha256,
            "indexed_objects": len(objects),
            "success_metadata_objects": len(success_items),
            "generation_size_md5_verified_records": len(rows),
            "verified_payload_bytes_streamed": payload_bytes,
            "payload_hash_of_ordered_per_object_sha256_digests": _ordered_payload_digest(rows),
        },
        "workers": args.workers,
        "elapsed_seconds": elapsed,
        "records_per_second": len(rows) / max(elapsed, 1e-9),
        "groups": report,
        "identity_policy": {
            "raw_identity_values_persisted": False,
            "raw_task_strings_persisted": False,
            "hash_domain": HASH_DOMAIN,
            "conservative_link_rule": (
                "connected components join lab+building, lab+robot, scene, user, and robot "
                "hashes; exact workspaces still require source-authoritative reconciliation"
            ),
        },
        "access": {
            "raw_metadata_json_streamed": True,
            "video_audio_trajectory_payload_accessed": False,
            "validation_or_test_split_accessed": False,
            "sealed_audit_loaded": False,
            "model_or_gpu_used": False,
            "paid_compute": False,
        },
        "hashed_records_sha256": _sha256(output_rows),
        "hashed_records_path": str(output_rows),
    }
    result_path = args.output_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    hashes = {
        path.name: _sha256(path)
        for path in sorted(args.output_dir.iterdir())
        if path.is_file() and path.name != "artifact-hashes.json"
    }
    (args.output_dir / "artifact-hashes.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "elapsed_seconds": elapsed,
                "records_per_second": result["records_per_second"],
                "groups": report["conservative_linked_grouping"],
                "task_hashes": report["exact_normalized_task_support"]["unique_task_hashes"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
