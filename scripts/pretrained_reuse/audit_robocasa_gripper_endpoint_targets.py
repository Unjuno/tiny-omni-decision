"""Audit whether endpoint-sign labels miss gripper command changes within a horizon.

The audit reads only the frozen RoboCasa TRAIN episodes and their registered
train query windows. It does not read validation records, media, or model
outputs. Zero-valued action samples are reported separately because treating
zero as a state versus a no-op changes the meaning of a "transition".
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ARCHIVE_SHA256 = "3cd50388e7f37a32806ac25d5b7bff1414033868db47d7bedadcfaf04edbe8f4"
FEATURES_SHA256 = "bcef0a745a5e0047b2f21159d36fa5b9ba0605d942335394a88b2f3b66df9f07"
EXPECTED_ROWS = 3045
EXPECTED_GROUPS = 68
EXPECTED_EPISODES = 68
EXPECTED_ENDPOINT_POSITIVES = 340
HORIZON = 20
ACTION_WIDTH = 12
GRIPPER_CLOSE_INDEX = 11


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_id_sha256(sample_ids: list[str]) -> str:
    return hashlib.sha256(("\n".join(sample_ids) + "\n").encode("utf-8")).hexdigest()


def summarize_window(action_values: np.ndarray) -> dict[str, int | bool]:
    """Compare the registered endpoint target with two explicit event proxies."""
    values = np.asarray(action_values, dtype=np.float64)
    if values.ndim != 1 or values.size != HORIZON + 1:
        raise ValueError(f"each action window must contain {HORIZON + 1} scalar samples")
    if not np.isfinite(values).all():
        raise ValueError("action window contains non-finite values")
    signs = np.sign(values)
    adjacent_changes = int(np.count_nonzero(signs[1:] != signs[:-1]))
    nonzero_signs = signs[signs != 0]
    nonzero_reversals = int(np.count_nonzero(nonzero_signs[1:] != nonzero_signs[:-1]))
    return {
        "endpoint_sign_change": bool(signs[0] != signs[-1]),
        "adjacent_sign_change_count_including_zero": adjacent_changes,
        "any_adjacent_sign_change_including_zero": adjacent_changes > 0,
        "nonzero_sign_reversal_count_after_zero_removal": nonzero_reversals,
        "any_nonzero_sign_reversal_after_zero_removal": nonzero_reversals > 0,
        "zero_sample_count": int(np.count_nonzero(signs == 0)),
    }


def _read_train_arrays(features_path: Path) -> dict[str, np.ndarray]:
    keys = (
        "train_sample_ids",
        "train_episode_ids",
        "train_group_ids",
        "train_query_frames",
        "train_gripper_change_targets",
    )
    with np.load(features_path, allow_pickle=False) as archive:
        missing = [key for key in keys if key not in archive.files]
        if missing:
            raise ValueError(f"frozen feature cache is missing train arrays: {missing}")
        return {key: np.asarray(archive[key]) for key in keys}


def _episode_parquet_members(archive: tarfile.TarFile) -> dict[int, tarfile.TarInfo]:
    members: dict[int, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        if not member.isfile() or not member.name.endswith(".parquet"):
            continue
        name = Path(member.name).name
        if not name.startswith("episode_") or not name.endswith(".parquet"):
            continue
        try:
            episode = int(name[len("episode_") : -len(".parquet")])
        except ValueError:
            continue
        if episode in members:
            raise ValueError(f"duplicate parquet archive member for episode {episode}")
        members[episode] = member
    return members


def audit_train_targets(
    archive_path: Path,
    features_path: Path,
    *,
    expected_archive_sha256: str = ARCHIVE_SHA256,
    expected_features_sha256: str = FEATURES_SHA256,
) -> dict[str, Any]:
    if sha256_file(archive_path) != expected_archive_sha256:
        raise ValueError("source archive hash does not match the frozen TRAIN source")
    if sha256_file(features_path) != expected_features_sha256:
        raise ValueError("feature cache hash does not match the frozen TRAIN feature artifact")

    arrays = _read_train_arrays(features_path)
    ids = [str(value) for value in arrays["train_sample_ids"].tolist()]
    episodes = arrays["train_episode_ids"].astype(np.int64)
    groups = [str(value) for value in arrays["train_group_ids"].tolist()]
    queries = arrays["train_query_frames"].astype(np.int64)
    registered = arrays["train_gripper_change_targets"].astype(np.int64)
    lengths = {len(ids), len(episodes), len(groups), len(queries), len(registered)}
    if lengths != {EXPECTED_ROWS}:
        raise ValueError(f"unexpected train-array row counts: {sorted(lengths)}")
    if len(set(ids)) != EXPECTED_ROWS:
        raise ValueError("train sample IDs are not unique")
    if len(set(groups)) != EXPECTED_GROUPS or len(set(episodes.tolist())) != EXPECTED_EPISODES:
        raise ValueError("frozen TRAIN group or episode count differs from the audited split")
    if int(registered.sum()) != EXPECTED_ENDPOINT_POSITIVES or not set(
        registered.tolist()
    ) <= {0, 1}:
        raise ValueError("registered endpoint targets differ from the frozen TRAIN summary")

    grouped: dict[int, list[int]] = defaultdict(list)
    for index, episode in enumerate(episodes.tolist()):
        grouped[int(episode)].append(index)

    import pyarrow.parquet as pq

    endpoint_confusion = Counter()
    nonzero_confusion = Counter()
    transition_buckets = Counter()
    per_group_any_adjacent = Counter()
    per_group_any_nonzero_reversal = Counter()
    per_episode_any_adjacent = Counter()
    per_episode_any_nonzero_reversal = Counter()
    raw_sign_counts = Counter()
    raw_value_min = float("inf")
    raw_value_max = float("-inf")
    zero_window_count = 0
    total_adjacent_changes = 0
    windows_with_any_adjacent = 0
    windows_with_any_nonzero_reversal = 0
    endpoint_matches = 0
    inspected_rows = 0

    with tarfile.open(archive_path, "r:") as archive:
        parquet_members = _episode_parquet_members(archive)
        for episode, row_indices in grouped.items():
            member = parquet_members.get(episode)
            if member is None:
                raise FileNotFoundError(f"pinned TRAIN parquet missing for episode {episode}")
            stream = archive.extractfile(member)
            if stream is None:
                raise OSError(f"could not read TRAIN parquet for episode {episode}")
            table = pq.read_table(io.BytesIO(stream.read()), columns=["action"])
            action_column = table["action"].combine_chunks()
            action = np.asarray(action_column.values.to_numpy(), dtype=np.float64).reshape(
                -1, ACTION_WIDTH
            )
            if not np.isfinite(action).all():
                raise ValueError(f"non-finite TRAIN action in episode {episode}")
            raw_value_min = min(raw_value_min, float(action[:, GRIPPER_CLOSE_INDEX].min()))
            raw_value_max = max(raw_value_max, float(action[:, GRIPPER_CLOSE_INDEX].max()))
            signs_in_episode = np.sign(action[:, GRIPPER_CLOSE_INDEX])
            raw_sign_counts.update({
                "negative": int(np.count_nonzero(signs_in_episode < 0)),
                "zero": int(np.count_nonzero(signs_in_episode == 0)),
                "positive": int(np.count_nonzero(signs_in_episode > 0)),
            })
            episode_any_adjacent = False
            episode_any_nonzero = False
            for index in row_indices:
                query = int(queries[index])
                future = query + HORIZON
                if query < 0 or future >= len(action):
                    raise ValueError(f"TRAIN query outside episode {episode} action rows")
                values = action[query : future + 1, GRIPPER_CLOSE_INDEX]
                result = summarize_window(values)
                endpoint = int(result["endpoint_sign_change"])
                if endpoint != int(registered[index]):
                    raise ValueError(f"registered target mismatch for TRAIN sample {ids[index]}")
                any_adjacent = int(result["any_adjacent_sign_change_including_zero"])
                any_nonzero = int(result["any_nonzero_sign_reversal_after_zero_removal"])
                endpoint_confusion[(endpoint, any_adjacent)] += 1
                nonzero_confusion[(endpoint, any_nonzero)] += 1
                transition_count = int(result["adjacent_sign_change_count_including_zero"])
                transition_buckets[min(transition_count, 3)] += 1
                total_adjacent_changes += transition_count
                windows_with_any_adjacent += any_adjacent
                windows_with_any_nonzero_reversal += any_nonzero
                zero_window_count += int(result["zero_sample_count"] > 0)
                endpoint_matches += int(endpoint == any_adjacent)
                episode_any_adjacent |= bool(any_adjacent)
                episode_any_nonzero |= bool(any_nonzero)
                inspected_rows += 1
            per_episode_any_adjacent["positive" if episode_any_adjacent else "none"] += 1
            per_episode_any_nonzero_reversal[
                "positive" if episode_any_nonzero else "none"
            ] += 1
            group = groups[row_indices[0]]
            if any(groups[index] != group for index in row_indices):
                raise ValueError(f"one TRAIN episode maps to multiple frozen groups: {episode}")
            if episode_any_adjacent:
                per_group_any_adjacent[group] += 1
            if episode_any_nonzero:
                per_group_any_nonzero_reversal[group] += 1

    def confusion_payload(counter: Counter, positive_name: str) -> dict[str, int]:
        return {
            "endpoint_0_event_0": counter[(0, 0)],
            "endpoint_0_event_1": counter[(0, 1)],
            "endpoint_1_event_0": counter[(1, 0)],
            "endpoint_1_event_1": counter[(1, 1)],
            "endpoint_positive": counter[(1, 0)] + counter[(1, 1)],
            f"{positive_name}_positive": counter[(0, 1)] + counter[(1, 1)],
            "agreement_rows": counter[(0, 0)] + counter[(1, 1)],
        }

    if inspected_rows != EXPECTED_ROWS:
        raise ValueError(f"inspected {inspected_rows} rows, expected {EXPECTED_ROWS}")
    return {
        "status": "PASS_TRAIN_ONLY_ENDPOINT_TARGET_SEMANTIC_AUDIT",
        "scope": "frozen seed-17 TRAIN query windows and source TRAIN Parquet only",
        "rows": inspected_rows,
        "episodes": len(grouped),
        "groups": len(set(groups)),
        "sample_id_order_sha256": ordered_id_sha256(ids),
        "registered_endpoint_positive_count": int(registered.sum()),
        "registered_endpoint_positive_rate": float(registered.mean()),
        "action_channel": "action[11] gripper_close command",
        "window": {"start_inclusive": "q", "end_inclusive": "q+20", "samples": HORIZON + 1},
        "zero_semantics": (
            "not assumed; adjacent-sign and zero-removed alternatives reported separately"
        ),
        "action_channel_support": {
            "min": raw_value_min,
            "max": raw_value_max,
            "negative_samples": raw_sign_counts["negative"],
            "zero_samples": raw_sign_counts["zero"],
            "positive_samples": raw_sign_counts["positive"],
        },
        "adjacent_sign_change_including_zero": {
            "positive_windows": windows_with_any_adjacent,
            "positive_rate": windows_with_any_adjacent / inspected_rows,
            "windows_containing_zero": zero_window_count,
            "total_adjacent_changes": total_adjacent_changes,
            "change_count_bucket_rows": {
                "0": transition_buckets[0],
                "1": transition_buckets[1],
                "2": transition_buckets[2],
                "3_or_more": transition_buckets[3],
            },
            "endpoint_vs_any_event_cross_tab": confusion_payload(
                endpoint_confusion, "any_adjacent_event"
            ),
            "endpoint_agreement_rate": endpoint_matches / inspected_rows,
            "episodes_with_any_event": per_episode_any_adjacent["positive"],
            "groups_with_any_event": len(per_group_any_adjacent),
        },
        "nonzero_sign_reversal_after_zero_removal": {
            "positive_windows": windows_with_any_nonzero_reversal,
            "positive_rate": windows_with_any_nonzero_reversal / inspected_rows,
            "endpoint_vs_any_event_cross_tab": confusion_payload(
                nonzero_confusion, "any_nonzero_reversal"
            ),
            "episodes_with_any_reversal": per_episode_any_nonzero_reversal["positive"],
            "groups_with_any_reversal": len(per_group_any_nonzero_reversal),
        },
        "inputs": {
            "source_archive_sha256": expected_archive_sha256,
            "source_archive_bytes": archive_path.stat().st_size,
            "frozen_feature_cache_sha256": expected_features_sha256,
            "frozen_feature_cache_bytes": features_path.stat().st_size,
            "train_sample_ids_sha256": ordered_id_sha256(ids),
        },
        "validation_or_sealed_audit_read": False,
        "media_decoded": False,
        "model_loaded_or_run": False,
        "fit_or_checkpoint_selection": False,
        "gpu_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite prior audit output: {output}")
    result = audit_train_targets(
        args.archive.resolve(strict=True), args.features.resolve(strict=True)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
