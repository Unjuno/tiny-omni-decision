"""Measure whether CREMA-D TRAIN clips have distinct vote targets by input mode."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from scripts.audit_crema_d_train_vote_schema import (
    PINNED_RESPONSE_BLOB_SHA1,
    PINNED_REVISION,
    _request_bytes,
    build_preflight,
)

MODALITIES = {"1": "voice_only", "2": "face_only", "3": "audio_visual"}
PAIRS = (("voice_only", "face_only"), ("voice_only", "audio_visual"), ("face_only", "audio_visual"))
EMOTIONS = ("A", "D", "F", "H", "N", "S")
PAIR_NAMES = {
    ("voice_only", "face_only"): "voice_only__face_only",
    ("voice_only", "audio_visual"): "voice_only__audio_visual",
    ("face_only", "audio_visual"): "face_only__audio_visual",
}


def unbiased_squared_l2(counts_a: Iterable[int], counts_b: Iterable[int]) -> float:
    """Unbiased estimator of squared probability distance for independent votes."""
    a = np.asarray(tuple(counts_a), dtype=np.float64)
    b = np.asarray(tuple(counts_b), dtype=np.float64)
    if a.ndim != 1 or b.shape != a.shape or np.any(a < 0) or np.any(b < 0):
        raise ValueError("vote count vectors must be aligned nonnegative one-dimensional arrays")
    n = float(a.sum())
    m = float(b.sum())
    if n < 2 or m < 2:
        raise ValueError("at least two independent ratings per modality are required")
    return float(
        np.sum(
            a * (a - 1) / (n * (n - 1))
            + b * (b - 1) / (m * (m - 1))
            - 2 * a * b / (n * m)
        )
    )


def summarize_train_rows(
    rows: Iterable[dict[str, Any]],
    train_actor_ids: set[str],
    *,
    bootstrap_repetitions: int = 1000,
    expected_clips: int | None = 5235,
) -> dict[str, Any]:
    """Aggregate mode-target differences after actor filtering; emit no row IDs."""
    votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    raters: dict[tuple[str, str], set[str]] = defaultdict(set)
    all_raters_by_mode: dict[str, set[str]] = defaultdict(set)
    response_rows = 0
    skipped_nontrain = 0
    seen_response_keys: set[tuple[str, str, str]] = set()
    first_response_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    duplicate_keys: set[tuple[str, str, str]] = set()
    duplicate_audit = Counter()
    train_actors: set[str] = set()

    for row in rows:
        clip = str(row.get("clipName", "")).strip()
        actor_id = clip[:4] if len(clip) >= 4 and clip[:4].isdigit() else None
        if actor_id is None:
            raise ValueError("response has no recognizable actor group")
        if actor_id not in train_actor_ids:
            skipped_nontrain += 1
            continue

        # Do not access response labels or rater ID until the TRAIN group gate passes.
        raw_mode = str(row.get("queryType", "")).strip()
        label = str(row.get("respEmo", "")).strip()
        rater = str(row.get("localid", "")).strip()
        if raw_mode not in MODALITIES or label not in EMOTIONS or not rater:
            raise ValueError("invalid TRAIN modality, emotion code, or rater ID")
        mode = MODALITIES[raw_mode]
        response_rows += 1
        train_actors.add(actor_id)
        response_key = (clip, mode, rater)
        if response_key in seen_response_keys:
            duplicate_keys.add(response_key)
            duplicate_audit["extra_rows"] += 1
            first = first_response_by_key[response_key]
            duplicate_audit[
                "same_emotion_code_rows"
                if first.get("respEmo") == row.get("respEmo")
                else "different_emotion_code_rows"
            ] += 1
            duplicate_audit[
                "same_session_rows"
                if first.get("sessionNums") == row.get("sessionNums")
                else "different_session_rows"
            ] += 1
            duplicate_audit[
                "exact_duplicate_rows"
                if first == row
                else "nonidentical_duplicate_rows"
            ] += 1
            for field in first.keys() | row.keys():
                if first.get(field) != row.get(field):
                    field_name = str(field) if field else "unheaded_overflow"
                    duplicate_audit[f"different_field__{field_name}"] += 1
            continue
        seen_response_keys.add(response_key)
        first_response_by_key[response_key] = row
        votes[(clip, mode)][label] += 1
        raters[(clip, mode)].add(rater)
        all_raters_by_mode[mode].add(rater)

    if duplicate_keys:
        duplicate_audit["duplicate_keys"] = len(duplicate_keys)
        return {
            "status": "BLOCKED_SOURCE_RESPONSE_DUPLICATES",
            "scope": {
                "train_actor_groups_only": True,
                "nontrain_labels_or_rater_ids_accessed": False,
                "raw_response_text_or_clip_ids_emitted": False,
                "media_or_model_loaded": False,
            },
            "train_actor_groups": len(train_actors),
            "train_response_rows": response_rows,
            "nontrain_rows_skipped_before_label_access": skipped_nontrain,
            "duplicate_audit_aggregate_only": dict(sorted(duplicate_audit.items())),
            "mode_target_difference": "NOT_COMPUTED",
        }

    if train_actors != train_actor_ids:
        raise ValueError("response data does not cover the fixed TRAIN actor set")
    clips = sorted({clip for clip, _ in votes})
    if expected_clips is not None and len(clips) != expected_clips:
        raise ValueError(f"expected {expected_clips} TRAIN clips, found {len(clips)}")

    rows_by_actor: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {PAIR_NAMES[pair]: [] for pair in PAIRS}
    )
    clip_support: dict[str, Counter[str]] = defaultdict(Counter)
    same_clip_rater_overlap: dict[str, int] = {PAIR_NAMES[pair]: 0 for pair in PAIRS}
    label_counts_by_mode: dict[str, Counter[str]] = defaultdict(Counter)

    global_counts = {
        mode: np.zeros(len(EMOTIONS), dtype=np.float64) for mode in MODALITIES.values()
    }
    for (clip, mode), counter in votes.items():
        for index, label in enumerate(EMOTIONS):
            global_counts[mode][index] += counter.get(label, 0)
            label_counts_by_mode[mode][label] += counter.get(label, 0)
        clip_support[clip][mode] = sum(counter.values())
    global_probs = {
        mode: counts / counts.sum() for mode, counts in global_counts.items()
    }

    pair_clip_values: dict[str, list[float]] = {PAIR_NAMES[pair]: [] for pair in PAIRS}
    for clip in clips:
        actor_id = clip[:4]
        for mode in MODALITIES.values():
            if (clip, mode) not in votes:
                raise ValueError(f"TRAIN clip lacks a vote mode: {mode}")
        for mode_a, mode_b in PAIRS:
            name = PAIR_NAMES[(mode_a, mode_b)]
            overlap = raters[(clip, mode_a)] & raters[(clip, mode_b)]
            same_clip_rater_overlap[name] += len(overlap)
            counts_a = [votes[(clip, mode_a)].get(label, 0) for label in EMOTIONS]
            counts_b = [votes[(clip, mode_b)].get(label, 0) for label in EMOTIONS]
            value = unbiased_squared_l2(counts_a, counts_b)
            pair_clip_values[name].append(value)
            rows_by_actor[actor_id][name].append(value)

    if len(train_actors) < 2 or bootstrap_repetitions < 1:
        raise ValueError("actor-cluster bootstrap requires multiple actors and repetitions")
    rng = np.random.default_rng(17)
    actor_ids = sorted(train_actors)
    pair_results: dict[str, Any] = {}
    for pair in PAIRS:
        name = PAIR_NAMES[pair]
        actor_means = np.asarray(
            [np.mean(rows_by_actor[actor][name]) for actor in actor_ids], dtype=np.float64
        )
        draws = rng.integers(0, len(actor_ids), size=(bootstrap_repetitions, len(actor_ids)))
        boot_means = actor_means[draws].mean(axis=1)
        pair_results[name] = {
            "modalities": list(pair),
            "clips": len(pair_clip_values[name]),
            "mean_unbiased_squared_l2_clip_macro": float(np.mean(pair_clip_values[name])),
            "mean_unbiased_squared_l2_actor_macro": float(actor_means.mean()),
            "actor_bootstrap_seed": 17,
            "actor_bootstrap_repetitions": bootstrap_repetitions,
            "actor_bootstrap_ci95": [
                float(x) for x in np.quantile(boot_means, [0.025, 0.975])
            ],
            "same_clip_shared_rater_count": same_clip_rater_overlap[name],
            "independent_vote_estimator_valid": same_clip_rater_overlap[name] == 0,
            "marginal_squared_l2_descriptive_only": float(
                np.square(global_probs[pair[0]] - global_probs[pair[1]]).sum()
            ),
        }

    return {
        "scope": {
            "train_actor_groups_only": True,
            "nontrain_labels_or_rater_ids_accessed": False,
            "raw_response_text_or_clip_ids_emitted": False,
            "media_or_model_loaded": False,
        },
        "train_actor_groups": len(train_actors),
        "train_clips_with_all_three_modes": len(clips),
        "train_response_rows": response_rows,
        "nontrain_rows_skipped_before_label_access": skipped_nontrain,
        "rater_counts_by_mode": {
            mode: len(all_raters_by_mode[mode]) for mode in MODALITIES.values()
        },
        "vote_support_per_clip_mode": {
            mode: {
                "min": min(clip_support[clip][mode] for clip in clips),
                "median": int(np.median([clip_support[clip][mode] for clip in clips])),
                "max": max(clip_support[clip][mode] for clip in clips),
            }
            for mode in MODALITIES.values()
        },
        "class_vote_counts_by_mode": {
            mode: {label: label_counts_by_mode[mode][label] for label in EMOTIONS}
            for mode in MODALITIES.values()
        },
        "mode_pair_differences": pair_results,
    }


def audit() -> dict[str, Any]:
    preflight, train_actor_ids, tree = build_preflight()
    response_entry = next(
        item for item in tree if item.get("path") == "finishedResponses.csv"
    )
    if response_entry.get("sha") != PINNED_RESPONSE_BLOB_SHA1:
        raise ValueError("pinned response CSV Git blob SHA mismatch")
    response_bytes = _request_bytes(
        "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/"
        f"{PINNED_REVISION}/finishedResponses.csv"
    )
    blob_sha1 = hashlib.sha1(f"blob {len(response_bytes)}\0".encode() + response_bytes).hexdigest()
    if blob_sha1 != PINNED_RESPONSE_BLOB_SHA1:
        raise ValueError("downloaded response CSV does not match pinned Git blob")
    reader = csv.DictReader(io.StringIO(response_bytes.decode("utf-8-sig", errors="strict")))
    required = {"localid", "clipName", "respEmo", "queryType"}
    if not reader.fieldnames or not required.issubset(reader.fieldnames):
        raise ValueError("pinned response CSV schema is missing required columns")
    return {
        "source_revision": PINNED_REVISION,
        "source_tree_sha": preflight["git_tree_sha"],
        "response_git_blob_sha1": blob_sha1,
        "response_sha256": hashlib.sha256(response_bytes).hexdigest(),
        "response_size_bytes": len(response_bytes),
        "split": preflight["actor_split"]["splits"]["train"],
        "statistic": {
            "name": "unbiased squared L2 distance between per-clip categorical vote distributions",
            "formula": "sum_c[a_c(a_c-1)/(n(n-1)) + b_c(b_c-1)/(m(m-1)) - 2a_cb_c/(nm)]",
            "emotion_code_order": list(EMOTIONS),
            "does_not_require_resolving_N_semantics": True,
            "actor_bootstrap_repetitions": 1000,
        },
        "train_only_summary": summarize_train_rows(reader, train_actor_ids),
        "interpretation_limits": [
            "Differences may reflect rater pools or presentation effects.",
            "Descriptive only; does not prove separate heads improve Decision quality.",
            "Actor-cluster uncertainty uses 64 TRAIN actors; held-out votes are excluded.",
            "N-code semantics and model-weight rights remain unresolved; fitting is not admitted.",
            "Rater dependence across different clips is not modeled by actor bootstrap.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
