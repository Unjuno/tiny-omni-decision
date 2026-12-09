"""Re-score saved predictions on the length-matched subset; never runs inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from tiny_omni_decision.frozen_audio_evaluation import (
    CONDITIONS,
    four_choice_metric_summary,
    load_librispeech_other500_examples,
    sha256_file,
)


def select_length_matched_indices(
    examples: list[dict[str, Any]],
    token_lengths: dict[str, int],
    *,
    max_tokens: int = 64,
) -> tuple[list[int], list[int]]:
    """Keep paired rows only when every candidate in both banks fits the cap."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    included: list[int] = []
    excluded: list[int] = []
    for index, example in enumerate(examples):
        options = [
            option
            for condition in CONDITIONS
            for option in example["options_by_condition"][condition]
        ]
        missing = sorted(set(options) - token_lengths.keys())
        if missing:
            raise ValueError("token lengths are missing candidate strings")
        if all(token_lengths[option] <= max_tokens for option in options):
            included.append(index)
        else:
            excluded.append(index)
    if not included:
        raise ValueError("no paired examples remain under the shared token cap")
    return included, excluded


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _paired_differences(
    examples: list[dict[str, Any]],
    predictions: dict[str, list[dict[str, Any]]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    if replicates < 100:
        raise ValueError("paired bootstrap requires at least 100 replicates")
    speakers = sorted({str(row["speaker_id"]) for row in examples})
    if len(speakers) != len(examples):
        raise ValueError("this sensitivity analysis expects one query per speaker")
    by_id = {
        condition: {row["sample_id"]: row for row in predictions[condition]}
        for condition in CONDITIONS
    }
    by_speaker: dict[str, dict[str, dict[str, Any]]] = {}
    for example in examples:
        speaker = str(example["speaker_id"])
        by_speaker[speaker] = {}
        for condition in CONDITIONS:
            prediction = by_id[condition].get(example["id"])
            if prediction is None:
                raise ValueError(f"missing {condition} prediction for {example['id']}")
            by_speaker[speaker][condition] = prediction

    metric_names = ("accuracy", "nll", "brier", "ece_15_bins")
    differences = {metric: [] for metric in metric_names}
    rng = random.Random(seed)
    for _ in range(replicates):
        sampled = [rng.choice(speakers) for _ in speakers]
        sampled_predictions = {
            condition: [by_speaker[speaker][condition] for speaker in sampled]
            for condition in CONDITIONS
        }
        summaries = {
            condition: four_choice_metric_summary(sampled_predictions[condition])
            for condition in CONDITIONS
        }
        for metric in metric_names:
            differences[metric].append(
                float(summaries["hard_distractors"][metric])
                - float(summaries["random_distractors"][metric])
            )
    intervals = {}
    for metric, values in differences.items():
        values.sort()
        intervals[metric] = {
            "mean_difference": sum(values) / replicates,
            "percentile_95_ci": [
                values[math.floor(0.025 * (replicates - 1))],
                values[math.floor(0.975 * (replicates - 1))],
            ],
        }
    return {
        "unit": "query speaker, conditional on the fixed materialized choice banks",
        "groups": len(speakers),
        "replicates": replicates,
        "seed": seed,
        "difference_direction": "hard_distractors minus random_distractors",
        "metrics": intervals,
        "limitation": (
            "The donor-bank graph is connected; this bootstrap does not resample "
            "the choice-bank generation process or establish independent donor cohorts."
        ),
    }


def run_analysis(
    *,
    dataset_dir: Path,
    evaluation_dir: Path,
    bundle_dir: Path,
    output_dir: Path,
    bootstrap_replicates: int = 10_000,
    seed: int = 17,
) -> dict[str, Any]:
    evaluation_dir = evaluation_dir.resolve()
    bundle_dir = bundle_dir.resolve()
    dataset_dir = dataset_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")

    manifest_path = (
        Path(__file__).resolve().parents[2]
        / "manifests"
        / "pretrained_reuse"
        / "librispeech-other500-audio-hard-negative-eval-20261209.json"
    )
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_manifest, examples = load_librispeech_other500_examples(dataset_dir)
    if sha256_file(dataset_dir / "materialization-manifest.json") != source_manifest[
        "source"
    ]["materialization_manifest_sha256"]:
        raise ValueError("frozen dataset manifest hash differs from the source receipt")
    bundle_manifest_path = bundle_dir / "bundle-manifest.json"
    if sha256_file(bundle_manifest_path) != source_manifest["model"][
        "bundle_manifest_sha256"
    ]:
        raise ValueError("runtime bundle manifest hash differs from the source receipt")
    bundle_manifest = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
    source_report = evaluation_dir / "report.json"
    if sha256_file(source_report) != source_manifest["evaluation"]["report_sha256"]:
        raise ValueError("saved evaluation report hash mismatch")
    original_report = json.loads(source_report.read_text(encoding="utf-8"))

    tokenizer_dir = bundle_dir / "models" / "text-minilm-en"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    candidate_texts = sorted(
        {
            f"Candidate answer: {option}."
            for example in examples
            for condition in CONDITIONS
            for option in example["options_by_condition"][condition]
        }
    )
    token_lengths: dict[str, int] = {}
    for start in range(0, len(candidate_texts), 256):
        batch = candidate_texts[start : start + 256]
        rows = tokenizer(batch, truncation=False, padding=False)["input_ids"]
        for text, tokens in zip(batch, rows, strict=True):
            token_lengths[text.removeprefix("Candidate answer: ").removesuffix(".")] = len(tokens)
    included_indices, excluded_indices = select_length_matched_indices(
        examples, token_lengths, max_tokens=64
    )
    if (len(included_indices), len(excluded_indices)) != (339, 13):
        raise ValueError("expected the pinned length audit to select 339 and exclude 13 rows")

    prediction_files = {
        "random_distractors": evaluation_dir / "random_distractors-predictions.jsonl",
        "hard_distractors": evaluation_dir / "hard_distractors-predictions.jsonl",
    }
    predictions: dict[str, list[dict[str, Any]]] = {}
    for condition, path in prediction_files.items():
        condition_key = "random" if condition == "random_distractors" else "hard"
        expected_hash = source_manifest["evaluation"][f"{condition_key}_predictions_sha256"]
        if sha256_file(path) != expected_hash:
            raise ValueError(f"saved {condition} predictions hash mismatch")
        predictions[condition] = _load_jsonl(path)
        if len(predictions[condition]) != len(examples):
            raise ValueError(f"wrong saved prediction count for {condition}")

    for condition in CONDITIONS:
        for example, prediction in zip(examples, predictions[condition], strict=True):
            if (
                prediction["sample_id"] != example["id"]
                or prediction["target_index"] != example["target_index"]
                or prediction["speaker_id"] != example["speaker_id"]
            ):
                raise ValueError("saved predictions do not match the frozen paired examples")

    filtered_examples = [examples[index] for index in included_indices]
    filtered_predictions = {
        condition: [predictions[condition][index] for index in included_indices]
        for condition in CONDITIONS
    }
    excluded_ids = [examples[index]["id"] for index in excluded_indices]
    included_ids = [examples[index]["id"] for index in included_indices]
    metrics = {
        condition: four_choice_metric_summary(filtered_predictions[condition])
        for condition in CONDITIONS
    }
    full_metrics = {
        condition: four_choice_metric_summary(predictions[condition])
        for condition in CONDITIONS
    }
    for condition in CONDITIONS:
        for metric in ("accuracy", "nll", "brier", "ece_15_bins"):
            recorded = float(source_manifest["evaluation"][condition][metric])
            if not math.isclose(full_metrics[condition][metric], recorded, abs_tol=1e-10):
                raise ValueError(f"full-cohort {condition} {metric} does not match receipt")

    raw_ids = "\n".join(included_ids).encode("utf-8")
    raw_excluded = "\n".join(excluded_ids).encode("utf-8")
    excluded_have_long_random_candidate = all(
        any(
            token_lengths[option] > 64
            for option in example["options_by_condition"]["random_distractors"]
        )
        for example in (examples[index] for index in excluded_indices)
    )
    if not excluded_have_long_random_candidate:
        raise ValueError("an excluded row lacks an overlength random candidate")

    result = {
        "schema_version": 1,
        "id": "librispeech-other500-hardneg-length-sensitivity-20261209",
        "status": "completed_saved_prediction_sensitivity_analysis",
        "scope": (
            "paired post-hoc sensitivity only; no model load, inference, fit, calibration, "
            "or checkpoint selection"
        ),
        "inputs": {
            "dataset_manifest_sha256": sha256_file(dataset_dir / "materialization-manifest.json"),
            "evaluation_examples_sha256": sha256_file(dataset_dir / "evaluation-examples.jsonl"),
            "evaluation_report_sha256": sha256_file(source_report),
            "random_predictions_sha256": sha256_file(prediction_files["random_distractors"]),
            "hard_predictions_sha256": sha256_file(prediction_files["hard_distractors"]),
            "bundle_manifest_sha256": sha256_file(bundle_dir / "bundle-manifest.json"),
            "tokenizer_revision": (
                f"{bundle_manifest['models']['text']['id']}@"
                f"{bundle_manifest['models']['text']['revision']}"
            ),
        },
        "selection": {
            "runtime_candidate_template": "Candidate answer: {option}.",
            "token_limit": 64,
            "token_count_rule": (
                "exact local MiniLM tokenizer used by Path A runtime; "
                "no truncation during counting"
            ),
            "full_questions": len(examples),
            "questions_retained": len(included_indices),
            "questions_excluded_for_any_overlength_option": len(excluded_indices),
            "retained_ids_sha256": hashlib.sha256(raw_ids).hexdigest(),
            "excluded_ids_sha256": hashlib.sha256(raw_excluded).hexdigest(),
            "excluded_questions_have_long_random_candidate": excluded_have_long_random_candidate,
            "retained_questions_have_all_candidates_within_cap": all(
                token_lengths[option] <= 64
                for example in filtered_examples
                for condition in CONDITIONS
                for option in example["options_by_condition"][condition]
            ),
        },
        "metrics": metrics,
        "paired_bootstrap": _paired_differences(
            filtered_examples,
            filtered_predictions,
            replicates=bootstrap_replicates,
            seed=seed,
        ),
        "full_cohort_recomputed_metrics": full_metrics,
        "original_full_cohort_report_sha256": original_report.get(
            "reproducibility_attestation", {}
        ).get("executed_runner_sha256"),
        "interpretation": (
            "Sensitivity estimate on the fixed 339 paired examples whose eight candidate strings "
            "all fit the 64-token cap. "
            "This is not a new blind evaluation and does not replace the original 352-item report."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = run_analysis(
        dataset_dir=args.dataset_dir,
        evaluation_dir=args.evaluation_dir,
        bundle_dir=args.bundle_dir,
        output_dir=args.output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))
    print(json.dumps(result["paired_bootstrap"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
