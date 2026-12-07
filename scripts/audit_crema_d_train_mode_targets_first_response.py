"""Measure CREMA-D TRAIN mode-target differences under the published repeat rule."""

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

REQUIRED_COLUMNS = {
    "localid",
    "clipName",
    "queryType",
    "sessionNums",
    "pos",
    "respEmo",
}


def first_response_rows(
    rows: Iterable[dict[str, Any]], train_actor_ids: set[str]
) -> tuple[list[dict[str, Any]], dict[str, Any], set[str]]:
    """Keep the earliest log position per TRAIN rater/clip/mode, fail closed otherwise."""
    grouped: dict[
        tuple[str, str, str], list[tuple[str, int, str, dict[str, Any]]]
    ] = defaultdict(list)
    train_actors: set[str] = set()
    nontrain_rows = 0
    ungrouped_rows = 0
    train_rows = 0

    for row in rows:
        clip = str(row.get("clipName", "")).strip()
        actor_id = clip[:4] if len(clip) >= 4 and clip[:4].isdigit() else None
        if actor_id is None:
            ungrouped_rows += 1
            continue
        if actor_id not in train_actor_ids:
            nontrain_rows += 1
            continue

        # Do not read participant or label fields until the actor TRAIN gate passes.
        mode = str(row.get("queryType", "")).strip()
        participant = str(row.get("localid", "")).strip()
        session = str(row.get("sessionNums", "")).strip()
        label = str(row.get("respEmo", "")).strip()
        raw_pos = str(row.get("pos", "")).strip()
        if mode not in MODALITIES or not participant or not session or label not in EMOTIONS:
            raise ValueError("invalid TRAIN participant, mode, session, or emotion code")
        try:
            pos = int(raw_pos)
        except ValueError as exc:
            raise ValueError("TRAIN original log position is not an integer") from exc
        train_rows += 1
        train_actors.add(actor_id)
        grouped[(clip, mode, participant)].append((session, pos, label, row))

    selected: list[dict[str, Any]] = []
    duplicate_keys = 0
    extra_rows = 0
    conflicting_keys = 0
    for values in grouped.values():
        sessions = {value[0] for value in values}
        if len(sessions) != 1:
            raise ValueError(
                "same TRAIN rater/clip/mode occurs across sessions; "
                "first-response order is ambiguous"
            )
        positions = [value[1] for value in values]
        if len(set(positions)) != len(positions):
            raise ValueError("repeated TRAIN response rows share the same original log position")
        ordered = sorted(values, key=lambda value: value[1])
        if len(ordered) > 1:
            duplicate_keys += 1
            extra_rows += len(ordered) - 1
            if any(value[2] != ordered[0][2] for value in ordered[1:]):
                conflicting_keys += 1
        selected.append(ordered[0][3])

    summary = {
        "policy": (
            "minimum source `pos` per (TRAIN clip, modality, rater) "
            "after requiring one session"
        ),
        "source_position_semantics": "publisher README calls `pos` the original log file order",
        "train_rows_before_repeat_resolution": train_rows,
        "train_rows_after_repeat_resolution": len(selected),
        "duplicate_rater_clip_mode_keys": duplicate_keys,
        "later_repeat_rows_excluded_from_main_vote_target": extra_rows,
        "keys_with_later_response_code_different_from_first": conflicting_keys,
        "train_actor_groups": len(train_actors),
        "nontrain_rows_skipped_before_rater_or_label_access": nontrain_rows,
        "ungrouped_rows_skipped_before_rater_or_label_access": ungrouped_rows,
        "raw_ids_or_labels_emitted": False,
    }
    return selected, summary, train_actors


def summarize_modes(
    rows: Iterable[dict[str, Any]],
    train_actor_ids: set[str],
    *,
    bootstrap_repetitions: int = 1000,
    expected_clips: int | None = 5235,
) -> dict[str, Any]:
    """Estimate per-clip vote-distribution differences, clustered by TRAIN actor."""
    first_rows, repeat_summary, train_actors = first_response_rows(rows, train_actor_ids)
    if train_actors != train_actor_ids:
        raise ValueError("response data does not cover the fixed TRAIN actor set")

    votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    raters: dict[tuple[str, str], set[str]] = defaultdict(set)
    global_counts = {mode: Counter() for mode in MODALITIES.values()}
    for row in first_rows:
        clip = str(row["clipName"]).strip()
        mode = MODALITIES[str(row["queryType"]).strip()]
        label = str(row["respEmo"]).strip()
        participant = str(row["localid"]).strip()
        votes[(clip, mode)][label] += 1
        raters[(clip, mode)].add(participant)
        global_counts[mode][label] += 1

    clips = sorted({clip for clip, _ in votes})
    if expected_clips is not None and len(clips) != expected_clips:
        raise ValueError(f"expected {expected_clips} TRAIN clips, found {len(clips)}")
    by_actor: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {PAIR_NAMES[pair]: [] for pair in PAIRS}
    )
    by_pair: dict[str, list[float]] = {PAIR_NAMES[pair]: [] for pair in PAIRS}
    shared_raters = {PAIR_NAMES[pair]: 0 for pair in PAIRS}
    support: dict[str, list[int]] = {mode: [] for mode in MODALITIES.values()}
    majority_shares: dict[str, list[float]] = {mode: [] for mode in MODALITIES.values()}
    normalized_entropies: dict[str, list[float]] = {mode: [] for mode in MODALITIES.values()}
    tied_pluralities: dict[str, int] = {mode: 0 for mode in MODALITIES.values()}
    unanimous_clips: dict[str, int] = {mode: 0 for mode in MODALITIES.values()}
    majority_at_least_70: dict[str, int] = {mode: 0 for mode in MODALITIES.values()}
    within_clip_disagreements = {mode: 0 for mode in MODALITIES.values()}
    within_clip_pair_counts = {mode: 0 for mode in MODALITIES.values()}
    total_votes = {mode: 0 for mode in MODALITIES.values()}
    global_vote_counts = {mode: Counter() for mode in MODALITIES.values()}
    for clip in clips:
        for mode in MODALITIES.values():
            key = (clip, mode)
            if key not in votes:
                raise ValueError(f"TRAIN clip lacks vote mode {mode}")
            counts = np.asarray([votes[key].get(label, 0) for label in EMOTIONS], dtype=np.float64)
            count = int(counts.sum())
            shares = counts / count
            within_clip_pair_counts[mode] += count * (count - 1)
            within_clip_disagreements[mode] += count * (count - 1) - int(
                np.sum(counts * (counts - 1))
            )
            total_votes[mode] += count
            global_vote_counts[mode].update(votes[key])
            support[mode].append(count)
            majority_share = float(shares.max())
            majority_shares[mode].append(majority_share)
            normalized_entropies[mode].append(
                float(-sum(p * np.log2(p) for p in shares if p > 0) / np.log2(len(EMOTIONS)))
            )
            tied_pluralities[mode] += int(np.count_nonzero(counts == counts.max()) > 1)
            unanimous_clips[mode] += int(majority_share == 1.0)
            majority_at_least_70[mode] += int(majority_share >= 0.70)
        actor_id = clip[:4]
        for mode_a, mode_b in PAIRS:
            pair_name = PAIR_NAMES[(mode_a, mode_b)]
            a = [votes[(clip, mode_a)].get(label, 0) for label in EMOTIONS]
            b = [votes[(clip, mode_b)].get(label, 0) for label in EMOTIONS]
            distance = unbiased_squared_l2(a, b)
            by_pair[pair_name].append(distance)
            by_actor[actor_id][pair_name].append(distance)
            shared_raters[pair_name] += len(raters[(clip, mode_a)] & raters[(clip, mode_b)])

    if bootstrap_repetitions < 1 or len(train_actors) < 2:
        raise ValueError("actor-cluster bootstrap requires multiple actors and repetitions")
    rng = np.random.default_rng(17)
    actor_order = sorted(train_actors)
    pair_summary: dict[str, Any] = {}
    for pair in PAIRS:
        pair_name = PAIR_NAMES[pair]
        actor_means = np.asarray(
            [np.mean(by_actor[actor][pair_name]) for actor in actor_order], dtype=np.float64
        )
        draws = rng.integers(0, len(actor_order), size=(bootstrap_repetitions, len(actor_order)))
        boot_means = actor_means[draws].mean(axis=1)
        pair_summary[pair_name] = {
            "modalities": list(pair),
            "clips": len(by_pair[pair_name]),
            "mean_unbiased_squared_l2_clip_macro": float(np.mean(by_pair[pair_name])),
            "mean_unbiased_squared_l2_actor_macro": float(actor_means.mean()),
            "actor_bootstrap_seed": 17,
            "actor_bootstrap_repetitions": bootstrap_repetitions,
            "actor_bootstrap_ci95": [float(x) for x in np.quantile(boot_means, [0.025, 0.975])],
            "shared_rater_count_for_same_clip_across_modes": shared_raters[pair_name],
            "independent_vote_estimator_valid": shared_raters[pair_name] == 0,
        }

    nominal_alpha: dict[str, float | None] = {}
    for mode in MODALITIES.values():
        vote_count = total_votes[mode]
        expected_disagreement = (
            1.0
            - sum(count * (count - 1) for count in global_vote_counts[mode].values())
            / (vote_count * (vote_count - 1))
            if vote_count > 1
            else 0.0
        )
        nominal_alpha[mode] = (
            1.0
            - (within_clip_disagreements[mode] / within_clip_pair_counts[mode])
            / expected_disagreement
            if within_clip_pair_counts[mode] > 0 and expected_disagreement > 0
            else None
        )

    return {
        "status": "TRAIN_ONLY_FIRST_RESPONSE_RULE_APPLIED",
        "scope": {
            "train_actor_groups_only": True,
            "nontrain_label_or_rater_values_used": False,
            "raw_response_text_or_clip_ids_emitted": False,
            "media_or_model_loaded": False,
        },
        "first_response_reconciliation": repeat_summary,
        "train_clips_with_all_three_modes": len(clips),
        "vote_support_per_clip_mode": {
            mode: {
                "min": min(values),
                "median": int(np.median(values)),
                "max": max(values),
                "clips_with_at_least_8_votes": sum(value >= 8 for value in values),
            }
            for mode, values in support.items()
        },
        "annotator_agreement_per_clip_mode": {
            mode: {
                "mean_majority_vote_share_clip_macro": float(np.mean(majority_shares[mode])),
                "median_majority_vote_share": float(np.median(majority_shares[mode])),
                "clips_with_unique_plurality": len(clips) - tied_pluralities[mode],
                "clips_with_tied_plurality": tied_pluralities[mode],
                "clips_with_majority_vote_share_at_least_0_70": majority_at_least_70[mode],
                "unanimous_clips": unanimous_clips[mode],
                "mean_normalized_vote_entropy": float(np.mean(normalized_entropies[mode])),
                "nominal_krippendorff_alpha": nominal_alpha[mode],
            }
            for mode in MODALITIES.values()
        },
        "class_vote_counts_by_mode": {
            mode: {label: global_counts[mode][label] for label in EMOTIONS}
            for mode in MODALITIES.values()
        },
        "mode_pair_differences": pair_summary,
        "interpretation_limits": [
            "Vote targets are subjective perceived-emotion labels, not general Decision targets.",
            "A target-distribution difference does not prove modality-specific heads or losses "
            "improve model quality.",
            "The fixed TRAIN-only bootstrap has 64 actor clusters; it is not held-out "
            "quality evidence.",
            "The N-code interpretation and model-weight licensing implications remain unresolved.",
            "Cross-clip rater dependence is not modeled.",
        ],
    }


def audit() -> dict[str, Any]:
    preflight, train_actor_ids, tree = build_preflight()
    entry = next(item for item in tree if item.get("path") == "finishedResponses.csv")
    if entry.get("sha") != PINNED_RESPONSE_BLOB_SHA1:
        raise ValueError("pinned clean response CSV Git blob SHA mismatch")
    payload = _request_bytes(
        f"https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/{PINNED_REVISION}/finishedResponses.csv"
    )
    blob_sha1 = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    if blob_sha1 != PINNED_RESPONSE_BLOB_SHA1:
        raise ValueError("response payload does not match pinned Git blob")
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig", errors="strict")))
    if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
        raise ValueError("pinned response CSV lacks required columns")
    return {
        "source_revision": PINNED_REVISION,
        "source_tree_sha": preflight["git_tree_sha"],
        "response_git_blob_sha1": blob_sha1,
        "response_sha256": hashlib.sha256(payload).hexdigest(),
        "response_size_bytes": len(payload),
        "train_split": preflight["actor_split"]["splits"]["train"],
        "repeat_rule_source": (
            "original CREMA-D paper: first rating is used; repeat is consistency-only"
        ),
        "statistic": {
            "name": "unbiased squared L2 distance between per-clip categorical vote distributions",
            "emotion_code_order": list(EMOTIONS),
            "does_not_require_interpreting_emotion_N": True,
            "actor_bootstrap_repetitions": 1000,
        },
        "train_only_summary": summarize_modes(reader, train_actor_ids),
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
