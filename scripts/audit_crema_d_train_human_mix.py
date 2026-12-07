"""Compare a fixed human vote-distribution ensemble on CREMA-D TRAIN only."""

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
    unbiased_squared_l2,
)
from scripts.audit_crema_d_train_mode_targets_first_response import first_response_rows
from scripts.audit_crema_d_train_vote_schema import (
    PINNED_RESPONSE_BLOB_SHA1,
    PINNED_REVISION,
    _request_bytes,
    build_preflight,
)


def summarize_fixed_mix(
    rows: Iterable[dict[str, Any]],
    train_actor_ids: set[str],
    *,
    bootstrap_repetitions: int = 10_000,
    expected_clips: int | None = 5_235,
) -> dict[str, Any]:
    """Estimate 50:50 voice/face versus AV votes with paired actor bootstrap."""
    if bootstrap_repetitions < 1 or len(train_actor_ids) < 2:
        raise ValueError("actor-cluster bootstrap requires multiple actors and repetitions")
    first_rows, repeat_summary, actors = first_response_rows(rows, train_actor_ids)
    if actors != train_actor_ids:
        raise ValueError("response data does not cover the fixed TRAIN actor set")

    votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    raters: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in first_rows:
        clip = str(row["clipName"]).strip()
        mode = MODALITIES[str(row["queryType"]).strip()]
        label = str(row["respEmo"]).strip()
        rater = str(row["localid"]).strip()
        votes[(clip, mode)][label] += 1
        raters[(clip, mode)].add(rater)

    clips = sorted({clip for clip, _ in votes})
    if expected_clips is not None and len(clips) != expected_clips:
        raise ValueError(f"expected {expected_clips} TRAIN clips, found {len(clips)}")
    modes = tuple(MODALITIES.values())
    if len(modes) != 3:
        raise ValueError("the fixed ensemble requires exactly three audited modes")

    by_actor: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"face_only": [], "fixed_mix_50_50": []}
    )
    pair_overlap = {
        "voice_only__face_only": 0,
        "voice_only__audio_visual": 0,
        "face_only__audio_visual": 0,
    }
    for clip in clips:
        per_mode: dict[str, list[int]] = {}
        for mode in modes:
            key = (clip, mode)
            if key not in votes:
                raise ValueError(f"TRAIN clip lacks required mode {mode}")
            per_mode[mode] = [votes[key].get(label, 0) for label in EMOTIONS]
        voice, face, av = (per_mode[name] for name in modes)
        for first, second, key in (
            ("voice_only", "face_only", "voice_only__face_only"),
            ("voice_only", "audio_visual", "voice_only__audio_visual"),
            ("face_only", "audio_visual", "face_only__audio_visual"),
        ):
            pair_overlap[key] += len(raters[(clip, first)] & raters[(clip, second)])

        actor_id = clip[:4]
        face_to_av = unbiased_squared_l2(face, av)
        voice_to_av = unbiased_squared_l2(voice, av)
        voice_to_face = unbiased_squared_l2(voice, face)
        # Euclidean identity: ||(V+F)/2 - A||² = (||V-A||² + ||F-A||²)/2 - ||V-F||²/4.
        mixed_to_av = 0.5 * (voice_to_av + face_to_av) - 0.25 * voice_to_face
        by_actor[actor_id]["face_only"].append(face_to_av)
        by_actor[actor_id]["fixed_mix_50_50"].append(mixed_to_av)

    if any(pair_overlap.values()):
        raise ValueError(
            "same-clip cross-mode rater overlap invalidates independent-vote estimates"
        )
    if set(by_actor) != train_actor_ids:
        raise ValueError("clip-level actor groups do not match the fixed TRAIN actor set")

    actor_order = sorted(train_actor_ids)
    face_actor_means = np.asarray(
        [np.mean(by_actor[actor]["face_only"]) for actor in actor_order], dtype=np.float64
    )
    mix_actor_means = np.asarray(
        [np.mean(by_actor[actor]["fixed_mix_50_50"]) for actor in actor_order], dtype=np.float64
    )
    delta_actor_means = mix_actor_means - face_actor_means
    rng = np.random.default_rng(17)
    draws = rng.integers(
        0, len(actor_order), size=(bootstrap_repetitions, len(actor_order))
    )
    face_boot = face_actor_means[draws].mean(axis=1)
    mix_boot = mix_actor_means[draws].mean(axis=1)
    delta_boot = delta_actor_means[draws].mean(axis=1)

    def interval(values: np.ndarray) -> list[float]:
        return [float(value) for value in np.quantile(values, [0.025, 0.975])]

    face_mean = float(face_actor_means.mean())
    mix_mean = float(mix_actor_means.mean())
    delta_mean = float(delta_actor_means.mean())
    return {
        "status": "TRAIN_ONLY_FIXED_HUMAN_TARGET_DIAGNOSTIC",
        "source_revision": PINNED_REVISION,
        "scope": {
            "train_actor_groups_only": True,
            "nontrain_labels_or_rater_ids_accessed": False,
            "raw_response_text_or_clip_ids_emitted": False,
            "media_or_model_loaded": False,
            "model_accuracy_or_branch_specialization_measured": False,
        },
        "first_response_reconciliation": repeat_summary,
        "clips": len(clips),
        "actor_groups": len(actor_order),
        "estimator": (
            "unbiased squared-L2 distance between vote-distribution predictions "
            "and independent AV human votes"
        ),
        "ensemble": {
            "weights": {"voice_only": 0.5, "face_only": 0.5},
            "weights_selected_using_data": False,
        },
        "face_only_to_audio_visual": {
            "actor_macro_mean": face_mean,
            "actor_bootstrap_ci95": interval(face_boot),
        },
        "fixed_ensemble_to_audio_visual": {
            "actor_macro_mean": mix_mean,
            "actor_bootstrap_ci95": interval(mix_boot),
        },
        "ensemble_minus_face_only": {
            "actor_macro_mean": delta_mean,
            "paired_actor_bootstrap_ci95": interval(delta_boot),
            "interpretation": (
                "positive values mean the fixed ensemble is farther from AV human votes"
            ),
        },
        "paired_bootstrap": {
            "unit": "CREMA-D TRAIN actor",
            "shared_actor_draws_for_all_conditions": True,
            "seed": 17,
            "repetitions": bootstrap_repetitions,
        },
        "cross_mode_same_clip_rater_overlap": pair_overlap,
        "interpretation_limits": [
            "This compares human vote distributions, not model predictions or model accuracy.",
            "A fixed 50:50 mixture is not evidence that learned cross-attention "
            "or separate losses help.",
            "The sample is a subjective acted-emotion TRAIN corpus with 64 actors, "
            "not held-out quality evidence.",
            "The result must not be used to tune a model or infer the broader "
            "multimodal product target.",
        ],
    }


def audit() -> dict[str, Any]:
    preflight, train_actor_ids, tree = build_preflight()
    entry = next(item for item in tree if item.get("path") == "finishedResponses.csv")
    if entry.get("sha") != PINNED_RESPONSE_BLOB_SHA1:
        raise ValueError("pinned response CSV Git blob SHA mismatch")
    payload = _request_bytes(
        f"https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/{PINNED_REVISION}/finishedResponses.csv"
    )
    blob_sha1 = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    if blob_sha1 != PINNED_RESPONSE_BLOB_SHA1:
        raise ValueError("response payload does not match pinned Git blob")
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig", errors="strict")))
    required = {"localid", "clipName", "queryType", "sessionNums", "pos", "respEmo"}
    if not reader.fieldnames or not required.issubset(reader.fieldnames):
        raise ValueError("pinned response CSV schema is missing required columns")
    return {
        "source_revision": PINNED_REVISION,
        "source_tree_sha": preflight["git_tree_sha"],
        "response_git_blob_sha1": blob_sha1,
        "response_sha256": hashlib.sha256(payload).hexdigest(),
        "response_size_bytes": len(payload),
        "train_split": preflight["actor_split"]["splits"]["train"],
        "bootstrap_repetitions": 10_000,
        "train_only_result": summarize_fixed_mix(reader, train_actor_ids),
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
