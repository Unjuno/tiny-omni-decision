"""Measure whether the frozen LibriSpeech readout uses aligned audio features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.pretrained_reuse.audit_librispeech_train_choice_bias import sha256_file

VALIDATION_SHA256 = "275216551a02203bc9159ebd2cc1046d7a0160203ee66c17f36ed6e6f146838c"
CHECKPOINT_SHA256 = "24ec19cb7e590d5c0243b1e4885c663356401f0bbf73ca6f0487cace348e5f77"
AUDIO_CACHE_SHA256 = "9befbf361034b151aadfdfe0a5c79fda48ac406f7b2fe5c51a5e8749f2535f2e"
TEXT_CACHE_SHA256 = "75d5fecd358498c1c9f13ad39ea7eada2e155e9da13894d8f50e883c9fd4c13a"


def _cluster_bootstrap_interval(
    correct: np.ndarray,
    shuffled: np.ndarray,
    clusters: list[str],
    *,
    seed: int = 1701,
    replicates: int = 2_000,
) -> dict[str, Any]:
    groups = sorted(set(clusters))
    by_group = {group: np.flatnonzero(np.asarray(clusters) == group) for group in groups}
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        indices = np.concatenate([by_group[group] for group in sampled])
        deltas[replicate] = float(correct[indices].mean() - shuffled[indices].mean())
    return {
        "unit": "validation donor-connected component",
        "clusters": len(groups),
        "replicates": replicates,
        "seed": seed,
        "accuracy_delta_correct_audio_minus_permuted": float(correct.mean() - shuffled.mean()),
        "percentile_95_interval": [
            float(np.quantile(deltas, 0.025)),
            float(np.quantile(deltas, 0.975)),
        ],
    }


def _donor_component_labels(rows: list[dict[str, Any]]) -> list[str]:
    parents: dict[str, str] = {}

    def find(item: str) -> str:
        parents.setdefault(item, item)
        if parents[item] != item:
            parents[item] = find(parents[item])
        return parents[item]

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for row in rows:
        sample_id = str(row["sample_id"])
        for donor_id in row["distractor_ids_by_condition"]["exact_wordcount_hard"]:
            union(sample_id, str(donor_id))
    return [find(str(row["sample_id"])) for row in rows]


def evaluate_audio_alignment(
    *,
    exact_validation: Path,
    checkpoint: Path,
    audio_cache: Path,
    text_cache: Path,
    output: Path,
) -> dict[str, Any]:
    # Keep metadata and bootstrap helpers importable in the lightweight CPU CI
    # environment; model inference still requires the optional ``ml`` extra.
    import torch

    from scripts.pretrained_reuse.evaluate_librispeech_exact_length_patha import (
        _load_cache,
        _load_jsonl,
    )
    from scripts.pretrained_reuse.fleurs_patha_support import metric_summary
    from tiny_omni_decision.audio_runtime import pair_candidate_features
    from tiny_omni_decision.decision import FrozenFeatureCandidateScorer

    if output.exists():
        raise FileExistsError(output)
    if sha256_file(exact_validation) != VALIDATION_SHA256:
        raise ValueError("exact validation JSONL hash mismatch")
    if sha256_file(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("selected Path A checkpoint hash mismatch")
    rows = _load_jsonl(exact_validation)
    if len(rows) != 3_467 or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("unexpected or duplicate validation rows")
    if sha256_file(audio_cache) != AUDIO_CACHE_SHA256:
        raise ValueError("validation audio feature cache hash mismatch")
    if sha256_file(text_cache) != TEXT_CACHE_SHA256:
        raise ValueError("text feature cache hash mismatch")
    audio = _load_cache(audio_cache, "audio")
    with np.load(text_cache, allow_pickle=False) as cached:
        text_keys = [str(value) for value in cached["texts"]]
        text_values = cached["features"].astype(np.float32)
    if (
        len(text_keys) != len(set(text_keys))
        or len(text_keys) != len(text_values)
        or not np.isfinite(text_values).all()
    ):
        raise ValueError("invalid text feature cache")
    text = dict(zip(text_keys, text_values, strict=True))
    question_key = "Question: Which exact transcript matches the spoken audio?"
    if question_key not in text:
        raise ValueError("cached question embedding missing")
    audio_keys = [f"{row['sample_id']}.flac" for row in rows]
    if any(key not in audio for key in audio_keys):
        raise ValueError("audio feature missing for validation row")

    rng = np.random.default_rng(17)
    shuffled_order = rng.permutation(len(rows))
    donor_indices = np.empty(len(rows), dtype=np.int64)
    donor_indices[shuffled_order] = np.roll(shuffled_order, 1)
    if np.any(donor_indices == np.arange(len(rows))):
        raise AssertionError("audio permutation must be a derangement")

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = FrozenFeatureCandidateScorer(feature_size=2_688, hidden_size=128)
    model.load_state_dict(state, strict=True)
    model.eval()
    correct_probabilities: list[np.ndarray] = []
    shuffled_probabilities: list[np.ndarray] = []
    targets: list[int] = []
    predictions: list[dict[str, Any]] = []
    with torch.inference_mode():
        for index, row in enumerate(rows):
            options = row["options_by_condition"]["exact_wordcount_hard"]
            target = int(row["target_index"])
            if len(options) != 4 or options[target] != row["target_text"]:
                raise ValueError(f"invalid option target: {row['sample_id']}")
            candidate_keys = [f"Candidate answer: {option}." for option in options]
            if any(key not in text for key in candidate_keys):
                raise ValueError(f"candidate text feature missing: {row['sample_id']}")
            candidates = torch.from_numpy(np.stack([text[key] for key in candidate_keys]))
            question = torch.from_numpy(text[question_key])
            aligned = pair_candidate_features(
                torch.from_numpy(audio[audio_keys[index]]), question, candidates
            )
            mismatched = pair_candidate_features(
                torch.from_numpy(audio[audio_keys[donor_indices[index]]]), question, candidates
            )
            aligned_probs = torch.softmax(model(aligned).float(), -1).numpy().astype(np.float64)
            mismatched_probs = (
                torch.softmax(model(mismatched).float(), -1).numpy().astype(np.float64)
            )
            correct_probabilities.append(aligned_probs)
            shuffled_probabilities.append(mismatched_probs)
            targets.append(target)
            predictions.append(
                {
                    "sample_id": row["sample_id"],
                    "speaker_id": row["speaker_id"],
                    "target_index": target,
                    "aligned_audio_probabilities": aligned_probs.tolist(),
                    "permuted_audio_probabilities": mismatched_probs.tolist(),
                    "aligned_audio_correct": int(aligned_probs.argmax()) == target,
                    "permuted_audio_correct": int(mismatched_probs.argmax()) == target,
                }
            )
    aligned_array = np.stack(correct_probabilities)
    shuffled_array = np.stack(shuffled_probabilities)
    target_array = np.asarray(targets, dtype=np.int64)
    aligned_correct = aligned_array.argmax(axis=1) == target_array
    shuffled_correct = shuffled_array.argmax(axis=1) == target_array
    output.mkdir(parents=True, exist_ok=False)
    predictions_path = output / "predictions.jsonl"
    predictions_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions),
        encoding="utf-8",
    )
    report = {
        "status": "complete_fixed_checkpoint_audio_alignment_diagnostic",
        "evaluation_scope": "exposed development validation only; not blind audit",
        "checkpoint_selection_or_training": False,
        "sealed_audit_opened": False,
        "rows": len(rows),
        "audio_permutation": "fixed seed 17 random derangement over validation utterances",
        "metrics": {
            "aligned_audio": metric_summary(aligned_array, target_array),
            "permuted_audio": metric_summary(shuffled_array, target_array),
        },
        "accuracy_delta_donor_component_bootstrap": _cluster_bootstrap_interval(
            aligned_correct, shuffled_correct, _donor_component_labels(rows)
        ),
        "inputs_sha256": {
            "exact_validation": sha256_file(exact_validation),
            "checkpoint": sha256_file(checkpoint),
            "audio_cache": sha256_file(audio_cache),
            "text_cache": sha256_file(text_cache),
        },
        "predictions_path": str(predictions_path),
        "predictions_sha256": sha256_file(predictions_path),
        "limitations": [
            "The validation set has already been used for model selection and is exposed.",
            "A single deterministic audio derangement is a sensitivity diagnostic, "
            "not a new benchmark.",
            "Donor-connected components are a structural clustering proxy; they do not "
            "prove statistical independence.",
            "The intervention measures dependence on aligned audio features, "
            "not general audio quality.",
        ],
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-validation", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audio-cache", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_audio_alignment(
        exact_validation=args.exact_validation,
        checkpoint=args.checkpoint,
        audio_cache=args.audio_cache,
        text_cache=args.text_cache,
        output=args.output,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
