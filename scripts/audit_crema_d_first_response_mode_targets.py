"""Audit CREMA-D TRAIN mode-specific crowd targets under the published first-response rule."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.audit_crema_d_train_mode_target_difference import (
    EMOTIONS,
    MODALITIES,
    PAIR_NAMES,
    PAIRS,
    unbiased_squared_l2,
)
from scripts.audit_crema_d_train_vote_schema import (
    PINNED_RESPONSE_BLOB_SHA1,
    PINNED_REVISION,
    _request_bytes,
    build_preflight,
)
from scripts.reconcile_crema_d_train_repeat_responses import (
    REPEAT_PATH,
    _git_blob_sha1,
    _train_rows,
)


def canonicalize_clean_groups(
    clean_groups: dict[tuple[str, str, str], list[tuple[str, str, str, str]]],
    repeat_groups: dict[tuple[str, str, str], list[tuple[str, str, str, str]]],
) -> tuple[dict[tuple[str, str], Counter[str]], dict[str, Any]]:
    """Apply the paper's first-presentation rule without changing source files.

    Group keys are (participant, clip, raw modality). Values are
    (session, source position, question number, source-native emotion code).
    The actor split must already have been applied by `_train_rows`.
    """
    votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    duplicate_keys = 0
    extra_rows = 0
    conflicting_repeat_keys = 0
    first_matches_repeat = 0

    for (participant, clip, raw_mode), values in clean_groups.items():
        if raw_mode not in MODALITIES:
            raise ValueError("unknown TRAIN modality")
        parsed: list[tuple[int, tuple[str, str, str, str]]] = []
        for value in values:
            session, position, question, code = value
            if code not in EMOTIONS:
                raise ValueError("unknown source-native TRAIN emotion code")
            try:
                numeric_position = int(position)
            except ValueError as exc:
                raise ValueError("TRAIN source position must be an integer") from exc
            if not session or not question:
                raise ValueError("TRAIN duplicate audit requires session and question keys")
            parsed.append((numeric_position, value))

        if len(parsed) > 1:
            duplicate_keys += 1
            extra_rows += len(parsed) - 1
            if len({value[0] for _, value in parsed}) != 1:
                raise ValueError("duplicate ratings cross sessions; source order is ambiguous")
            positions = [position for position, _ in parsed]
            if len(set(positions)) != len(positions):
                raise ValueError("duplicate ratings have tied source positions")
            raw_values = repeat_groups.get((participant, clip, raw_mode), [])
            if not Counter(values) <= Counter(raw_values):
                raise ValueError("clean TRAIN rows do not match the pinned repeat-inclusive source")
            raw_positions: list[tuple[int, tuple[str, str, str, str]]] = []
            for raw_value in raw_values:
                try:
                    raw_positions.append((int(raw_value[1]), raw_value))
                except ValueError as exc:
                    raise ValueError("repeat-inclusive source position must be an integer") from exc
            clean_first = min(parsed, key=lambda item: item[0])[1]
            raw_first = min(raw_positions, key=lambda item: item[0])[1]
            if clean_first != raw_first:
                raise ValueError("published clean table does not retain the first source response")
            first_matches_repeat += 1
            if any(value[3] != clean_first[3] for _, value in parsed):
                conflicting_repeat_keys += 1

        first_value = min(parsed, key=lambda item: item[0])[1]
        label = first_value[3]
        mode = MODALITIES[raw_mode]
        votes[(clip, mode)][label] += 1

    return votes, {
        "clean_duplicate_keys": duplicate_keys,
        "extra_rows_not_used_as_target_votes": extra_rows,
        "duplicate_keys_with_conflicting_codes": conflicting_repeat_keys,
        "duplicate_keys_verified_against_repeat_inclusive_source": first_matches_repeat,
        "first_source_position_used_for_each_duplicate_key": True,
    }


def summarize_first_response_targets(
    clean_groups: dict[tuple[str, str, str], list[tuple[str, str, str, str]]],
    repeat_groups: dict[tuple[str, str, str], list[tuple[str, str, str, str]]],
    *,
    train_actor_ids: set[str],
    bootstrap_repetitions: int = 10_000,
    expected_clips: int = 5_235,
) -> dict[str, Any]:
    """Compare TRAIN human target distributions without emitting row identities."""
    votes, duplicate_summary = canonicalize_clean_groups(clean_groups, repeat_groups)
    clips = sorted({clip for clip, _ in votes})
    actors = {clip[:4] for clip in clips}
    if actors != train_actor_ids:
        raise ValueError("canonicalized rows do not cover the fixed TRAIN actor groups")
    if len(clips) != expected_clips:
        raise ValueError(f"expected {expected_clips} TRAIN clips, found {len(clips)}")
    if bootstrap_repetitions < 1:
        raise ValueError("bootstrap repetitions must be positive")

    pair_clip_values: dict[str, list[float]] = {PAIR_NAMES[pair]: [] for pair in PAIRS}
    actor_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {PAIR_NAMES[pair]: [] for pair in PAIRS}
    )
    all_counts = {mode: np.zeros(len(EMOTIONS), dtype=np.float64) for mode in MODALITIES.values()}
    support: dict[str, list[int]] = {mode: [] for mode in MODALITIES.values()}
    for clip in clips:
        for mode in MODALITIES.values():
            key = (clip, mode)
            if key not in votes:
                raise ValueError(f"TRAIN clip lacks a target mode: {mode}")
            support[mode].append(sum(votes[key].values()))
            for index, code in enumerate(EMOTIONS):
                all_counts[mode][index] += votes[key].get(code, 0)
        for pair in PAIRS:
            mode_a, mode_b = pair
            name = PAIR_NAMES[pair]
            counts_a = [votes[(clip, mode_a)].get(code, 0) for code in EMOTIONS]
            counts_b = [votes[(clip, mode_b)].get(code, 0) for code in EMOTIONS]
            value = unbiased_squared_l2(counts_a, counts_b)
            pair_clip_values[name].append(value)
            actor_values[clip[:4]][name].append(value)

    actor_ids = sorted(actors)
    if len(actor_ids) < 2:
        raise ValueError("actor-cluster bootstrap needs at least two actors")
    rng = np.random.default_rng(17)
    draws = rng.integers(0, len(actor_ids), size=(bootstrap_repetitions, len(actor_ids)))
    result_pairs: dict[str, Any] = {}
    probabilities = {mode: counts / counts.sum() for mode, counts in all_counts.items()}
    for pair in PAIRS:
        name = PAIR_NAMES[pair]
        per_actor = np.asarray(
            [np.mean(actor_values[actor][name]) for actor in actor_ids], dtype=np.float64
        )
        boot = per_actor[draws].mean(axis=1)
        result_pairs[name] = {
            "modalities": list(pair),
            "clips": len(pair_clip_values[name]),
            "mean_unbiased_squared_l2_clip_macro": float(np.mean(pair_clip_values[name])),
            "mean_unbiased_squared_l2_actor_macro": float(np.mean(per_actor)),
            "actor_bootstrap_seed": 17,
            "actor_bootstrap_repetitions": bootstrap_repetitions,
            "actor_bootstrap_ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "marginal_squared_l2_descriptive_only": float(
                np.square(probabilities[pair[0]] - probabilities[pair[1]]).sum()
            ),
        }

    return {
        "status": "TRAIN_FIRST_RESPONSE_TARGET_DIAGNOSTIC",
        "scope": {
            "train_actor_groups_only": True,
            "validation_evaluation_or_sealed_audit_labels_accessed": False,
            "media_model_or_gpu_accessed": False,
            "source_rows_modified_or_rewritten": False,
            "raw_participant_clip_ids_or_labels_emitted": False,
        },
        "train_actor_groups": len(actor_ids),
        "train_clips_with_all_three_modes": len(clips),
        "target_votes_after_first_response_rule": sum(sum(c.values()) for c in votes.values()),
        "first_response_rule": (
            "For duplicate participant/clip/mode keys, use the lowest original-log `pos`; "
            "the pinned paper says the first presentation is the dataset rating and later "
            "repeats are consistency checks. The published `finishedResponses.csv` retains "
            "the first-position row for each observed duplicate key, verified against the "
            "pinned repeat-inclusive source."
        ),
        "duplicate_audit_aggregate_only": duplicate_summary,
        "support_per_clip_mode": {
            mode: {
                "min": int(min(values)),
                "median": int(np.median(values)),
                "max": int(max(values)),
            }
            for mode, values in support.items()
        },
        "mode_pair_differences": result_pairs,
        "interpretation_limits": [
            "This measures human vote targets, not model performance or branch utility.",
            "The sample contains 64 TRAIN actors; actor-bootstrap intervals do not establish broad "
            "human-population generalization.",
            "The source-native N label meaning remains unresolved; no label was renamed.",
            "ODbL/DbCL effects on model distribution remain under review; no model fit "
            "is admitted.",
        ],
    }


def audit() -> dict[str, Any]:
    preflight, train_actor_ids, tree = build_preflight()
    entries = {item.get("path"): item for item in tree}
    clean_entry = entries.get("finishedResponses.csv")
    repeat_entry = entries.get(REPEAT_PATH)
    if clean_entry is None or repeat_entry is None:
        raise ValueError("pinned tree lacks response tables required by the paper's repeat rule")
    if clean_entry.get("sha") != PINNED_RESPONSE_BLOB_SHA1:
        raise ValueError("pinned clean response blob SHA mismatch")

    base = f"https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/{PINNED_REVISION}"
    clean_bytes = _request_bytes(f"{base}/finishedResponses.csv")
    repeat_bytes = _request_bytes(f"{base}/{REPEAT_PATH}")
    if _git_blob_sha1(clean_bytes) != clean_entry["sha"]:
        raise ValueError("clean response bytes do not match pinned Git blob")
    if _git_blob_sha1(repeat_bytes) != repeat_entry["sha"]:
        raise ValueError("repeat-inclusive response bytes do not match pinned Git blob")

    clean_groups, clean_count, skipped_clean, ungrouped_clean = _train_rows(
        clean_bytes, train_actor_ids
    )
    repeat_groups, repeat_count, skipped_repeat, ungrouped_repeat = _train_rows(
        repeat_bytes, train_actor_ids
    )
    summary = summarize_first_response_targets(
        clean_groups,
        repeat_groups,
        train_actor_ids=train_actor_ids,
    )
    summary.update(
        {
            "source_revision": PINNED_REVISION,
            "source_tree_sha": preflight["git_tree_sha"],
            "train_actor_id_sha256": preflight["actor_split"]["splits"]["train"]["actor_id_sha256"],
            "source_files": {
                "finishedResponses.csv": {
                    "bytes": len(clean_bytes),
                    "git_blob_sha1": _git_blob_sha1(clean_bytes),
                    "sha256": hashlib.sha256(clean_bytes).hexdigest(),
                    "train_rows": clean_count,
                    "nontrain_rows_skipped_before_label_access": skipped_clean,
                    "unidentifiable_asset_rows_skipped_before_label_access": ungrouped_clean,
                },
                REPEAT_PATH: {
                    "bytes": len(repeat_bytes),
                    "git_blob_sha1": _git_blob_sha1(repeat_bytes),
                    "sha256": hashlib.sha256(repeat_bytes).hexdigest(),
                    "train_rows": repeat_count,
                    "nontrain_rows_skipped_before_label_access": skipped_repeat,
                    "unidentifiable_asset_rows_skipped_before_label_access": ungrouped_repeat,
                },
            },
        }
    )
    return summary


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
