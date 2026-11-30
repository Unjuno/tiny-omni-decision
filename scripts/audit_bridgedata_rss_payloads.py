"""Validate a deterministic RSS-only BridgeData payload sample by HTTP ranges."""

from __future__ import annotations

import argparse
import binascii
import gzip
import hashlib
import json
import pickle
import random
import struct
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scripts.audit_bridgedata_language_content import fetch_ranges

LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
LOCAL_SIGNATURE = 0x04034B50
MAX_MEMBER_UNCOMPRESSED_BYTES = 8 * 1024 * 1024
MAX_SAMPLE_COMPRESSED_BYTES = 128 * 1024 * 1024
USER_AGENT = "tiny-omni-bridgedata-rss-payload-audit/1"


class RestrictedNumpyUnpickler(pickle.Unpickler):
    """Permit only NumPy reconstruction primitives used by the source pickles."""

    _allowed: dict[tuple[str, str], Any] = {
        ("numpy.core.numeric", "_frombuffer"): np._core.numeric._frombuffer,
        ("numpy._core.numeric", "_frombuffer"): np._core.numeric._frombuffer,
        ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
        ("numpy._core.multiarray", "scalar"): np._core.multiarray.scalar,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
    }

    def find_class(self, module: str, name: str) -> Any:
        try:
            return self._allowed[(module, name)]
        except KeyError as error:
            raise pickle.UnpicklingError(f"disallowed pickle global {module}.{name}") from error


def select_rss_samples(
    index_report: dict[str, Any],
    language_rows: dict[str, dict[str, Any]],
    *,
    seed: int = 17,
    per_environment: int = 5,
) -> list[dict[str, Any]]:
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in index_report["episodes"]:
        session_parts = episode["session"].split("/")
        if len(session_parts) < 3 or session_parts[1] != "rss":
            continue
        if episode["frame_count"] < 3:
            continue
        if not {"lang.txt", "obs_dict.pkl", "policy_out.pkl"} <= set(episode["members"]):
            continue
        lang = episode["members"]["lang.txt"]
        language = language_rows.get(lang["name"])
        if language is None or language["normalized_sha256"] is None:
            continue
        candidates[session_parts[2]].append(
            {
                **episode,
                "environment": session_parts[2],
                "instruction_hash": language["normalized_sha256"],
            }
        )

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for environment in sorted(candidates):
        rows = sorted(candidates[environment], key=lambda row: row["episode"])
        rng.shuffle(rows)
        seen_sessions: set[str] = set()
        seen_instructions: set[str] = set()
        for row in rows:
            if row["session"] in seen_sessions or row["instruction_hash"] in seen_instructions:
                continue
            selected.append(row)
            seen_sessions.add(row["session"])
            seen_instructions.add(row["instruction_hash"])
            if len(seen_sessions) == per_environment:
                break
        if len(seen_sessions) < per_environment:
            raise ValueError(f"not enough unique session/instruction samples in {environment}")
    return selected


def parse_local_header(block: bytes, expected_name: str, expected_method: int) -> dict[str, int]:
    if len(block) < LOCAL_HEADER.size:
        raise ValueError("truncated local ZIP header")
    fields = LOCAL_HEADER.unpack_from(block)
    if fields[0] != LOCAL_SIGNATURE:
        raise ValueError(f"invalid local ZIP signature for {expected_name}")
    flags, method, name_length, extra_length = fields[2], fields[3], fields[-2], fields[-1]
    if flags & 0x0001:
        raise ValueError(f"encrypted member is not allowed: {expected_name}")
    if method != expected_method:
        raise ValueError(f"local/central compression mismatch: {expected_name}")
    name_end = LOCAL_HEADER.size + name_length
    if name_end > len(block):
        raise ValueError(f"truncated local member name: {expected_name}")
    encoding = "utf-8" if flags & 0x0800 else "cp437"
    local_name = block[LOCAL_HEADER.size : name_end].decode(encoding, errors="strict")
    if local_name != expected_name:
        raise ValueError(f"local/central member name mismatch: {expected_name}")
    return {"header_bytes": name_end + extra_length}


def decompress_payload(compressed: bytes, member: dict[str, Any]) -> bytes:
    if member["uncompressed_bytes"] > MAX_MEMBER_UNCOMPRESSED_BYTES:
        raise ValueError(f"uncompressed member exceeds cap: {member['name']}")
    method = member["compression_method"]
    if method == 0:
        payload = compressed
    elif method == 8:
        payload = zlib.decompress(compressed, -15)
    else:
        raise ValueError(f"unsupported compression method {method}: {member['name']}")
    if len(payload) != member["uncompressed_bytes"]:
        raise ValueError(f"uncompressed length mismatch: {member['name']}")
    if binascii.crc32(payload) & 0xFFFFFFFF != int(member["crc32"], 16):
        raise ValueError(f"CRC mismatch: {member['name']}")
    return payload


def _finite_array(value: Any) -> bool:
    return (
        isinstance(value, np.ndarray)
        and np.issubdtype(value.dtype, np.number)
        and bool(np.isfinite(value).all())
    )


def validate_trajectory(obs_payload: bytes, action_payload: bytes) -> dict[str, Any]:
    observations = RestrictedNumpyUnpickler(__import__("io").BytesIO(obs_payload)).load()
    actions = RestrictedNumpyUnpickler(__import__("io").BytesIO(action_payload)).load()
    if not isinstance(observations, dict) or not isinstance(actions, list):
        raise ValueError("unexpected observation/action root types")
    state = observations.get("state")
    full_state = observations.get("full_state")
    timestamps = observations.get("time_stamp")
    action_rows = [entry.get("actions") for entry in actions if isinstance(entry, dict)]
    if len(action_rows) != len(actions) or not action_rows:
        raise ValueError("action list contains malformed entries")
    action_array = np.stack(action_rows)
    if not _finite_array(state) or not _finite_array(full_state) or not _finite_array(action_array):
        raise ValueError("state/action arrays are not finite numeric arrays")
    if state.ndim != 2 or full_state.ndim != 2 or action_array.ndim != 2:
        raise ValueError("state/action arrays are not rank two")
    if state.shape[1] != 7 or full_state.shape[1] != 7 or action_array.shape[1] != 7:
        raise ValueError("sample does not use the expected 7D state/action schema")
    if state.shape[0] != full_state.shape[0] or action_array.shape[0] != state.shape[0] - 1:
        raise ValueError("state/action sequence lengths are not aligned")
    time_values = np.asarray(timestamps, dtype=np.float64)
    if time_values.shape != (state.shape[0],) or not np.isfinite(time_values).all():
        raise ValueError("timestamps are malformed or non-finite")
    if not np.all(np.diff(time_values) > 0):
        raise ValueError("timestamps are not strictly increasing")
    return {
        "observation_rows": int(state.shape[0]),
        "action_rows": int(action_array.shape[0]),
        "state_shape": list(state.shape),
        "full_state_shape": list(full_state.shape),
        "action_shape": list(action_array.shape),
        "timestamp_min_delta": float(np.diff(time_values).min()),
        "action_min": action_array.min(axis=0).tolist(),
        "action_max": action_array.max(axis=0).tolist(),
        "policy_types": dict(
            Counter(str(entry.get("policy_type", "UNKNOWN")) for entry in actions)
        ),
    }


def audit_sample(
    index_report_gz: Path,
    language_hashes: Path,
    receipt_path: Path,
    output_dir: Path,
    *,
    seed: int = 17,
    per_environment: int = 5,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to reuse output directory: {output_dir}")
    with gzip.open(index_report_gz, "rt", encoding="utf-8") as source:
        index_report = json.load(source)
    language_rows = {
        row["member"]: row
        for row in (
            json.loads(line) for line in language_hashes.read_text(encoding="utf-8").splitlines()
        )
    }
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    selected = select_rss_samples(
        index_report, language_rows, seed=seed, per_environment=per_environment
    )
    output_dir.mkdir(parents=True)
    items: list[dict[str, Any]] = []
    for sample_index, episode in enumerate(selected):
        sample_id = f"rss-{sample_index:03d}"
        episode["sample_id"] = sample_id
        for kind in ("obs_dict.pkl", "policy_out.pkl", "lang.txt"):
            items.append({"sample_id": sample_id, "kind": kind, **episode["members"][kind]})
        for frame in episode["frames"]:
            items.append(
                {"sample_id": sample_id, "kind": f"frame_{frame['frame_number']}", **frame}
            )
    compressed_total = sum(item["compressed_bytes"] for item in items)
    expanded_total = sum(item["uncompressed_bytes"] for item in items)
    if (
        compressed_total > MAX_SAMPLE_COMPRESSED_BYTES
        or expanded_total > MAX_SAMPLE_COMPRESSED_BYTES
    ):
        raise ValueError("sample exceeds configured acquisition bound")
    plan = {
        "schema": "bridgedata-rss-payload-sample-plan-v1",
        "seed": seed,
        "per_environment": per_environment,
        "environment_episode_counts": dict(Counter(row["environment"] for row in selected)),
        "sample_count": len(selected),
        "distinct_session_count": len({row["session"] for row in selected}),
        "distinct_normalized_instruction_count": len({row["instruction_hash"] for row in selected}),
        "compressed_bytes_upper_bound": compressed_total,
        "uncompressed_bytes_upper_bound": expanded_total,
        "items": [
            {
                key: value
                for key, value in item.items()
                if key not in {"crc32", "local_header_offset"}
            }
            for item in items
        ],
        "source": {
            "url": receipt["archive_url"],
            "etag": receipt["archive_etag"],
            "central_directory_sha256": receipt["central_directory_sha256"],
        },
    }
    (output_dir / "sample-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    free = __import__("shutil").disk_usage(output_dir.anchor).free
    if free < expanded_total + 2 * 1024**3:
        raise OSError("insufficient disk reserve for bounded RSS sample")

    ranges = [
        (
            item["local_header_offset"],
            min(item["local_header_offset"] + 511, receipt["archive_size_bytes"] - 1),
        )
        for item in items
    ]
    headers: dict[int, dict[str, int]] = {}
    for start in range(0, len(items), 128):
        batch = items[start : start + 128]
        blocks = fetch_ranges(
            ranges[start : start + 128],
            url=receipt["archive_url"],
            etag=receipt["archive_etag"],
            archive_bytes=receipt["archive_size_bytes"],
        )
        for item in batch:
            headers[item["local_header_offset"]] = parse_local_header(
                blocks[item["local_header_offset"]], item["name"], item["compression_method"]
            )

    payload_ranges = [
        (
            item["local_header_offset"] + headers[item["local_header_offset"]]["header_bytes"],
            item["local_header_offset"]
            + headers[item["local_header_offset"]]["header_bytes"]
            + item["compressed_bytes"]
            - 1,
        )
        for item in items
    ]
    compressed_data: dict[int, bytes] = {}
    for start in range(0, len(items), 128):
        batch = items[start : start + 128]
        chunks = fetch_ranges(
            payload_ranges[start : start + 128],
            url=receipt["archive_url"],
            etag=receipt["archive_etag"],
            archive_bytes=receipt["archive_size_bytes"],
        )
        for item, (data_start, _data_end) in zip(
            batch, payload_ranges[start : start + 128], strict=True
        ):
            compressed_data[item["local_header_offset"]] = chunks[data_start]

    by_id: dict[str, dict[str, Any]] = defaultdict(dict)
    file_records: list[dict[str, Any]] = []
    items_by_id: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for item in items:
        items_by_id[item["sample_id"]][item["kind"]] = item
        compressed = compressed_data[item["local_header_offset"]]
        payload = decompress_payload(compressed, item)
        if item["kind"].startswith("frame_"):
            image_path = output_dir / "frames" / item["sample_id"] / f"{item['kind']}.jpg"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(payload)
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                by_id[item["sample_id"]][item["kind"]] = {
                    "size": list(image.size),
                    "mode": image.mode,
                    "path": str(image_path),
                }
        elif item["kind"] == "lang.txt":
            by_id[item["sample_id"]]["instruction"] = payload.decode("utf-8-sig", errors="strict")
        else:
            payload_path = output_dir / "pickles" / item["sample_id"] / item["kind"]
            payload_path.parent.mkdir(parents=True, exist_ok=True)
            payload_path.write_bytes(payload)
            by_id[item["sample_id"]][item["kind"]] = str(payload_path)
        file_records.append(
            {
                "sample_id": item["sample_id"],
                "member": item["name"],
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "crc32": item["crc32"],
            }
        )

    samples = []
    for episode in selected:
        sample_id = episode["sample_id"]
        observations = (output_dir / "pickles" / sample_id / "obs_dict.pkl").read_bytes()
        actions = (output_dir / "pickles" / sample_id / "policy_out.pkl").read_bytes()
        metrics = validate_trajectory(observations, actions)
        samples.append(
            {
                "sample_id": sample_id,
                "episode": episode["episode"],
                "session": episode["session"],
                "environment": episode["environment"],
                "instruction_hash": episode["instruction_hash"],
                "instruction": by_id[sample_id]["instruction"],
                "trajectory_validation": metrics,
                "frames": {
                    key: value
                    for key, value in by_id[sample_id].items()
                    if key.startswith("frame_")
                },
            }
        )
    result = {
        **plan,
        "status": "PASS"
        if all(
            sample["trajectory_validation"]["action_rows"]
            == sample["trajectory_validation"]["observation_rows"] - 1
            for sample in samples
        )
        else "FAIL",
        "all_samples_passed": True,
        "all_payload_crc_and_size_checks_passed": True,
        "all_frames_decoded": True,
        "samples": samples,
        "files": file_records,
    }
    (output_dir / "sample-audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index_report_gz", type=Path)
    parser.add_argument("language_hashes", type=Path)
    parser.add_argument("download_receipt", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--per-environment", type=int, default=5)
    args = parser.parse_args()
    result = audit_sample(
        args.index_report_gz,
        args.language_hashes,
        args.download_receipt,
        args.output_dir,
        seed=args.seed,
        per_environment=args.per_environment,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "schema",
                    "status",
                    "sample_count",
                    "distinct_session_count",
                    "environment_episode_counts",
                    "compressed_bytes_upper_bound",
                    "uncompressed_bytes_upper_bound",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
