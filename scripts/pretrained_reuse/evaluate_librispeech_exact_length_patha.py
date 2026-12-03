"""Re-evaluate one frozen LibriSpeech Path A readout on length-matched choices."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.pretrained_reuse.build_librispeech_exact_length_task import sha256_file
from scripts.pretrained_reuse.fleurs_patha_support import metric_summary
from tiny_omni_decision.audio_runtime import pair_candidate_features
from tiny_omni_decision.dataset import sha256_file as repository_sha256
from tiny_omni_decision.decision import FrozenFeatureCandidateScorer

TRAIN_SHA256 = "a4d171d36237b44972361ccb0985889a98ddab47731173ddf2aca7ee3559e78c"
VALIDATION_SHA256 = "df2d590b97af91a847f0982c20d1e88a449d289327678f632504db560bcfb6ed"
CONDITIONS = ("random_distractors", "hard_distractors", "exact_wordcount_hard")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _load_cache(path: Path, key_name: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cached:
        ids = [str(value) for value in cached["ids"]]
        features = cached["features"]
    if len(ids) != len(set(ids)) or features.ndim != 2 or len(ids) != len(features):
        raise ValueError(f"invalid or duplicate {key_name} cache rows")
    if not np.isfinite(features).all():
        raise ValueError(f"non-finite {key_name} cache value")
    return dict(zip(ids, features.astype(np.float32), strict=True))


def evaluate(
    *,
    baseline_validation: Path,
    exact_validation: Path,
    checkpoint: Path,
    audio_cache: Path,
    text_cache: Path,
    output: Path,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if repository_sha256(baseline_validation) != VALIDATION_SHA256:
        raise ValueError("baseline validation JSONL differs from the frozen SHA-256")
    baseline = _load_jsonl(baseline_validation)
    exact = _load_jsonl(exact_validation)
    if len(baseline) != 3_467 or len(exact) != len(baseline):
        raise ValueError("unexpected validation row count")
    if [row["sample_id"] for row in baseline] != [row["sample_id"] for row in exact]:
        raise ValueError("length-matched validation changed sample IDs or order")
    for before, after in zip(baseline, exact, strict=True):
        for condition in ("random_distractors", "hard_distractors"):
            if (
                before["options_by_condition"][condition]
                != after["options_by_condition"][condition]
            ):
                raise ValueError("baseline distractor condition changed")
        if before["target_index"] != after["target_index"]:
            raise ValueError("target index changed")

    audio = _load_cache(audio_cache, "audio")
    with np.load(text_cache, allow_pickle=False) as cached:
        texts = [str(value) for value in cached["texts"]]
        vectors = cached["features"].astype(np.float32)
    if (
        len(texts) != len(set(texts))
        or len(texts) != len(vectors)
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("invalid or duplicate text feature cache rows")
    text = dict(zip(texts, vectors, strict=True))
    question_key = "Question: Which exact transcript matches the spoken audio?"
    if question_key not in text:
        raise ValueError("cached frozen question feature is missing")

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = FrozenFeatureCandidateScorer(feature_size=2_688, hidden_size=128)
    model.load_state_dict(state, strict=True)
    model.eval()
    started = time.perf_counter()
    results: dict[str, Any] = {}
    all_predictions = []
    with torch.inference_mode():
        for condition in CONDITIONS:
            rows = []
            targets = []
            correct = []
            statuses = []
            predictions = []
            for source, generated in zip(baseline, exact, strict=True):
                current = generated if condition == "exact_wordcount_hard" else source
                options = current["options_by_condition"][condition]
                expected = str(current["target_text"])
                target_index = int(current["target_index"])
                if len(options) != 4 or options[target_index] != expected:
                    raise ValueError(f"bad four-way label for {current['sample_id']}")
                audio_key = f"{current['sample_id']}.flac"
                if audio_key not in audio:
                    raise ValueError(f"missing cached audio embedding: {audio_key}")
                candidate_keys = [f"Candidate answer: {value}." for value in options]
                if any(key not in text for key in candidate_keys):
                    missing = [key for key in candidate_keys if key not in text]
                    raise ValueError(f"cached frozen text features missing {len(missing)} options")
                candidate_vectors = torch.from_numpy(
                    np.stack([text[key] for key in candidate_keys])
                )
                feature_rows = pair_candidate_features(
                    torch.from_numpy(audio[audio_key]),
                    torch.from_numpy(text[question_key]),
                    candidate_vectors,
                )
                logits = model(feature_rows).float()
                probabilities = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
                prediction = int(probabilities.argmax())
                targets.append(target_index)
                correct.append(prediction == target_index)
                statuses.append(generated["exact_wordcount_status"])
                rows.append(probabilities)
                predictions.append(
                    {
                        "sample_id": current["sample_id"],
                        "target_index": target_index,
                        "prediction_index": prediction,
                        "probabilities": probabilities.tolist(),
                        "correct": bool(prediction == target_index),
                        "exact_wordcount_status": generated["exact_wordcount_status"],
                    }
                )
            probability_matrix = np.stack(rows)
            target_array = np.asarray(targets, dtype=np.int64)
            results[condition] = {
                "metrics": metric_summary(probability_matrix, target_array),
                "fallback_rows": sum(status == "LEGACY_HARD_FALLBACK" for status in statuses)
                if condition == "exact_wordcount_hard"
                else 0,
                "predictions": predictions,
            }
            all_predictions.extend({"condition": condition, **row} for row in predictions)
    output.mkdir(parents=True, exist_ok=False)
    prediction_path = output / "predictions.jsonl"
    prediction_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in all_predictions),
        encoding="utf-8",
    )
    for condition in results:
        results[condition].pop("predictions")
    report = {
        "status": "complete_frozen_checkpoint_validation_diagnostic",
        "evaluation_scope": "exposed development validation only; not blind audit",
        "training_or_checkpoint_selection_performed": False,
        "sealed_audit_opened": False,
        "validation_examples": len(baseline),
        "exact_condition_rows": {
            "exact_wordcount": sum(
                row["exact_wordcount_status"] == "EXACT_WORDCOUNT" for row in exact
            ),
            "legacy_hard_fallback": sum(
                row["exact_wordcount_status"] == "LEGACY_HARD_FALLBACK" for row in exact
            ),
        },
        "metrics": results,
        "checkpoint_provenance": {
            "path": str(checkpoint),
            "sha256": sha256_file(checkpoint),
            "effective_config_path": str(checkpoint.parent / "effective-config.json"),
            "training_history_and_run_report_present": (
                (checkpoint.parent / "training-history.json").exists()
                or (checkpoint.parent / "training-history.jsonl").exists()
                or (checkpoint.parent / "run-report.json").exists()
            ),
            "selected_checkpoint_provenance": (
                "UNKNOWN; no history/run report found beside checkpoint"
            ),
        },
        "input_sha256": {
            "baseline_validation": repository_sha256(baseline_validation),
            "exact_length_validation": sha256_file(exact_validation),
            "checkpoint": sha256_file(checkpoint),
            "audio_cache": sha256_file(audio_cache),
            "text_cache": sha256_file(text_cache),
        },
        "prediction_file": str(prediction_path),
        "prediction_sha256": sha256_file(prediction_path),
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation_limit": (
            "This paired re-evaluation isolates changed validation choices for this fixed readout; "
            "the validation set was used during model training/selection and is not independent."
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-validation", type=Path, required=True)
    parser.add_argument("--exact-validation", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audio-cache", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(
        baseline_validation=args.baseline_validation,
        exact_validation=args.exact_validation,
        checkpoint=args.checkpoint,
        audio_cache=args.audio_cache,
        text_cache=args.text_cache,
        output=args.output,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "metrics"}, indent=2))
    print(json.dumps({key: value["metrics"] for key, value in report["metrics"].items()}, indent=2))


if __name__ == "__main__":
    main()
