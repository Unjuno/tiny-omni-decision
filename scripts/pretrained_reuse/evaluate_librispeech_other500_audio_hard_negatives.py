"""Evaluate one frozen Path A model on paired train-other-500 choices."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import subprocess
import tempfile
import time
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch

from tiny_omni_decision.audio_runtime import DecisionQuery, SpeechCommandsMultiQueryRuntime
from tiny_omni_decision.bundle_validation import verify_bundle

CONDITIONS = ("random_distractors", "hard_distractors")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metric_summary(predictions: list[dict[str, Any]]) -> dict[str, float | int]:
    if not predictions:
        raise ValueError("cannot score an empty prediction group")
    probabilities = np.asarray([item["probabilities"] for item in predictions], dtype=np.float64)
    targets = np.asarray([int(item["target_index"]) for item in predictions], dtype=np.int64)
    if probabilities.shape != (len(targets), 4):
        raise ValueError("four-option probability matrix is required")
    if not np.isfinite(probabilities).all() or not np.allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-5
    ):
        raise ValueError("probabilities must be finite and normalized")
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    target_probability = probabilities[np.arange(len(targets)), targets]
    one_hot = np.eye(4, dtype=np.float64)[targets]
    ece = 0.0
    bin_counts = []
    for index in range(15):
        low, high = index / 15, (index + 1) / 15
        mask = (confidence >= low) & (confidence < high if index < 14 else confidence <= high)
        count = int(mask.sum())
        bin_counts.append(count)
        if count:
            ece += count / len(targets) * abs(
                float(correct[mask].mean() - confidence[mask].mean())
            )
    return {
        "count": int(len(targets)),
        "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.maximum(target_probability, 1e-12)).mean()),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece_15_bins": float(ece),
        "ece_bin_counts": bin_counts,
        "query_count": int(len(targets)),
    }


def _bootstrap_differences(
    examples: list[dict[str, Any]],
    predictions_by_condition: dict[str, list[dict[str, Any]]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    if replicates < 100:
        raise ValueError("paired speaker bootstrap requires at least 100 replicates")
    speakers = sorted({str(item["speaker_id"]) for item in examples})
    by_speaker: dict[str, dict[str, list[dict[str, Any]]]] = {
        speaker: {condition: [] for condition in CONDITIONS} for speaker in speakers
    }
    for condition in CONDITIONS:
        predictions = predictions_by_condition[condition]
        if len(predictions) != len(examples):
            raise ValueError(f"wrong prediction count for {condition}")
        by_id = {item["sample_id"]: item for item in predictions}
        for example in examples:
            prediction = by_id.get(example["id"])
            if prediction is None:
                raise ValueError(f"missing {condition} prediction for {example['id']}")
            by_speaker[example["speaker_id"]][condition].append(prediction)
    rng = random.Random(seed)
    differences: dict[str, list[float]] = {
        metric: [] for metric in ("accuracy", "nll", "brier", "ece_15_bins")
    }
    for _ in range(replicates):
        sampled = [rng.choice(speakers) for _ in speakers]
        rows = {
            condition: [
                item for speaker in sampled for item in by_speaker[speaker][condition]
            ]
            for condition in CONDITIONS
        }
        hard = _metric_summary(rows["hard_distractors"])
        random_metrics = _metric_summary(rows["random_distractors"])
        for metric in differences:
            differences[metric].append(float(hard[metric]) - float(random_metrics[metric]))
    result = {}
    for metric, values in differences.items():
        values.sort()
        result[metric] = {
            "mean_difference": sum(values) / replicates,
            "percentile_95_ci": [
                values[math.floor(0.025 * (replicates - 1))],
                values[math.floor(0.975 * (replicates - 1))],
            ],
        }
    return {
        "unit": "LibriSpeech speaker IDs, keeping all utterances per sampled speaker",
        "speaker_groups": len(speakers),
        "replicates": replicates,
        "seed": seed,
        "low_power": len(speakers) < 200,
        "difference_direction": "hard_distractors minus random_distractors",
        "metrics": result,
    }


def _hardness_summary(examples: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "phoneme_similarity",
        "phoneme_bigram_dice",
        "vocabulary_jaccard",
        "word_count_delta",
        "character_length_ratio",
    )
    result = {}
    for condition in CONDITIONS:
        values = {field: [] for field in fields}
        for example in examples:
            for donor in example["distractors_by_condition"][condition]:
                for field in fields:
                    values[field].append(float(donor[field]))
        result[condition] = {
            field: sum(items) / len(items) if items else None
            for field, items in values.items()
        }
    return result


def _write_pcm16_wav(source: Path, destination: Path) -> str:
    pcm = []
    with av.open(str(source)) as container:
        if len(container.streams.audio) != 1:
            raise ValueError(f"expected one audio stream in {source}")
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            samples = frame.to_ndarray()
            if (
                frame.sample_rate != 16_000
                or frame.layout.nb_channels != 1
                or samples.dtype != np.int16
            ):
                raise ValueError(f"expected mono 16 kHz signed-16 FLAC: {source}")
            pcm.append(np.ascontiguousarray(samples.reshape(-1), dtype="<i2").tobytes())
    raw = b"".join(pcm)
    if not raw:
        raise ValueError(f"empty source audio: {source}")
    with wave.open(str(destination), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(raw)
    return hashlib.sha256(raw).hexdigest()


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--baseline-run-report", type=Path, required=True)
    parser.add_argument("--legacy-reference-report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    return parser.parse_args()


def _load_examples(dataset_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    materialization_path = dataset_dir / "materialization-manifest.json"
    examples_path = dataset_dir / "evaluation-examples.jsonl"
    manifest = json.loads(materialization_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "MATERIALIZED_DEVELOPMENT_EVALUATION_CANDIDATE":
        raise ValueError("dataset is not the expected source-verified development candidate")
    if (
        manifest.get("scope", {}).get("model_loaded") is not False
        or manifest.get("scope", {}).get("sealed_audit_accessed") is not False
    ):
        raise ValueError("materialization receipt indicates model or sealed-audit access")
    descriptor = manifest.get("evaluation_examples", {})
    if descriptor.get("sha256") != _sha256(examples_path):
        raise ValueError("frozen evaluation examples hash mismatch")
    examples = [
        json.loads(line)
        for line in examples_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(examples) != 352 or len({row["id"] for row in examples}) != 352:
        raise ValueError("expected exactly 352 unique frozen target examples")
    for row in examples:
        if row.get("target_index") not in range(4):
            raise ValueError("each frozen target must use a four-option target index")
        for condition in CONDITIONS:
            options = row["options_by_condition"][condition]
            if len(options) != 4 or len(set(options)) != 4:
                raise ValueError("each condition must contain four unique options")
            if options[row["target_index"]] != row["text"]:
                raise ValueError("paired conditions disagree on the target position")
    return manifest, examples


def _write_predictions(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return {"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size}


def evaluate(
    *,
    dataset_dir: Path,
    bundle: Path,
    baseline_run_report: Path,
    legacy_reference_report: Path | None = None,
    output_dir: Path,
    device: str = "cuda",
    seed: int = 17,
    bootstrap_replicates: int = 10_000,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError("output directory must be new")
    dataset_dir = dataset_dir.resolve()
    bundle = bundle.resolve()
    manifest, examples = _load_examples(dataset_dir)
    bundle_manifest = json.loads(
        (bundle / "bundle-manifest.json").read_text(encoding="utf-8")
    )
    verify_bundle(bundle, bundle_manifest)
    baseline = json.loads(baseline_run_report.read_text(encoding="utf-8"))
    if baseline.get("status") != "complete_frozen_audio_multiquery_development_experiment":
        raise ValueError("baseline run report does not match the frozen Path A run")
    if (
        baseline.get("test_split_loaded") is not False
        or baseline.get("sealed_audit_loaded") is not False
    ):
        raise ValueError("baseline metadata indicates test or sealed-audit access")
    readout_hash = baseline.get("model", {}).get("readout_state_dict_sha256")
    if readout_hash != bundle_manifest.get("models", {}).get("readout", {}).get("sha256"):
        raise ValueError("bundle readout differs from the frozen Path A baseline")
    baseline_model = baseline.get("model", {})
    for modality, model_prefix in (("audio", "audio"), ("text", "text")):
        bundled = bundle_manifest.get("models", {}).get(modality, {})
        if (
            baseline_model.get(f"{model_prefix}_weights_sha256")
            != bundled.get("weights_sha256")
        ):
            raise ValueError(f"bundle {modality} weights differ from the frozen baseline")
        if (
            baseline_model.get(f"{model_prefix}_revision") != bundled.get("revision")
            or baseline_model.get(f"{model_prefix}_id") != bundled.get("id")
        ):
            raise ValueError(f"bundle {modality} revision differs from the frozen baseline")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    output_dir.mkdir(parents=True)
    started_utc = datetime.now(UTC).isoformat()
    load_started = time.perf_counter()
    runtime = SpeechCommandsMultiQueryRuntime(
        bundle / "models",
        bundle / "readout" / "best-readout.pt",
        device=device,
        audio_cache_entries=0,
    )
    load_seconds = time.perf_counter() - load_started
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    unique_option_texts = sorted(
        {
            f"Candidate answer: {option}."
            for example in examples
            for condition in CONDITIONS
            for option in example["options_by_condition"][condition]
        }
    )
    tokenizer = runtime.text_tokenizer
    over_limit = 0
    maximum_tokens = 0
    token_length_by_text: dict[str, int] = {}
    for start in range(0, len(unique_option_texts), 256):
        batch = unique_option_texts[start : start + 256]
        token_rows = tokenizer(batch, truncation=False, padding=False)["input_ids"]
        lengths = [len(tokens) for tokens in token_rows]
        token_length_by_text.update(zip(batch, lengths, strict=True))
        over_limit += sum(length > 64 for length in lengths)
        maximum_tokens = max(maximum_tokens, max(lengths, default=0))
    del tokenizer
    long_candidate_texts = {
        text for text, length in token_length_by_text.items() if length > 64
    }
    truncation_by_condition = {}
    for condition in CONDITIONS:
        affected = [
            sum(
                f"Candidate answer: {option}." in long_candidate_texts
                for option in example["options_by_condition"][condition]
            )
            for example in examples
        ]
        truncation_by_condition[condition] = {
            "examples_with_any_candidate_truncated": sum(count > 0 for count in affected),
            "candidate_option_uses_truncated": sum(affected),
        }

    prediction_rows: dict[str, list[dict[str, Any]]] = {
        condition: [] for condition in CONDITIONS
    }
    inference_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="librispeech-other500-wav-") as temp_name:
        temp_dir = Path(temp_name)
        for index, example in enumerate(examples):
            relative_audio = Path(example["audio_path"])
            audio_path = (dataset_dir / relative_audio).resolve()
            if not audio_path.is_relative_to(dataset_dir):
                raise ValueError("audio path escapes the frozen dataset directory")
            if _sha256(audio_path) != example["audio_sha256"]:
                raise ValueError(f"frozen target media hash mismatch: {example['id']}")
            wav_path = temp_dir / f"{index:04d}.wav"
            pcm_sha = _write_pcm16_wav(audio_path, wav_path)
            wav_sha = _sha256(wav_path)
            queries = [
                DecisionQuery(
                    question=example["question"],
                    options=tuple(example["options_by_condition"][condition]),
                )
                for condition in CONDITIONS
            ]
            outputs = runtime.decide_many(
                wav_path,
                queries,
                expected_media_sha256=wav_sha,
            )
            if len(outputs) != len(CONDITIONS):
                raise ValueError("runtime returned an unexpected number of condition outputs")
            for condition, decision in zip(CONDITIONS, outputs, strict=True):
                probabilities = [float(value) for value in decision.probabilities.tolist()]
                if len(probabilities) != 4:
                    raise ValueError("runtime output must have four probabilities")
                prediction_rows[condition].append(
                    {
                        "sample_id": example["id"],
                        "speaker_id": example["speaker_id"],
                        "chapter_id": example["chapter_id"],
                        "audio_sha256": example["audio_sha256"],
                        "pcm16_sha256": pcm_sha,
                        "target_index": int(example["target_index"]),
                        "predicted_index": int(decision.predicted_index),
                        "probabilities": probabilities,
                        "confidence": float(decision.confidence),
                    }
                )
    inference_seconds = time.perf_counter() - inference_started
    if device == "cuda":
        torch.cuda.synchronize()
    if runtime.audio_encoder_calls != len(examples):
        raise ValueError("paired evaluation did not encode each target audio exactly once")
    metrics = {
        condition: _metric_summary(prediction_rows[condition]) for condition in CONDITIONS
    }
    paired = _bootstrap_differences(
        examples,
        prediction_rows,
        replicates=bootstrap_replicates,
        seed=seed,
    )
    prediction_files = {
        condition: _write_predictions(
            output_dir / f"{condition}-predictions.jsonl", prediction_rows[condition]
        )
        for condition in CONDITIONS
    }
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[2],
    ).stdout.strip()
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "complete_frozen_librispeech_other500_hard_negative_diagnostic",
        "source_commit": source_commit,
        "runner_sha256": _sha256(Path(__file__)),
        "started_utc": started_utc,
        "finished_utc": datetime.now(UTC).isoformat(),
        "scope": (
            "Same immutable Speech Commands Path A runtime evaluated once on paired "
            "random and hard transcript choices from source-group-disjoint train-other-500."
        ),
        "source": {
            "dataset_id": manifest["id"],
            "materialization_manifest_sha256": _sha256(
                dataset_dir / "materialization-manifest.json"
            ),
            "evaluation_examples_sha256": manifest["evaluation_examples"]["sha256"],
            "archive_md5": manifest["source"]["archive_md5"],
            "archive_sha256": manifest["source"]["archive_sha256"],
            "license": "CC BY 4.0; OpenSLR SLR12 attribution retained",
            "whisper_librispeech_pretraining_exposure": "UNKNOWN",
            "sealed_audit_loaded": False,
        },
        "baseline_reference": {
            "run_report_sha256": _sha256(baseline_run_report),
            "legacy_evaluation_report_sha256": (
                _sha256(legacy_reference_report)
                if legacy_reference_report is not None
                else None
            ),
        },
        "model": {
            "bundle_id": bundle_manifest.get("id"),
            "bundle_manifest_sha256": _sha256(bundle / "bundle-manifest.json"),
            "readout_sha256": readout_hash,
            "parameter_count": runtime.parameter_count,
            "audio_model_revision": "openai/whisper-tiny@169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
            "text_model_revision": (
                "sentence-transformers/paraphrase-MiniLM-L3-v2@"
                "4ca70771034acceecb2e72475f72050fcdde4ddc"
            ),
        },
        "conditions": {
            "same_audio_target_and_correct_position": True,
            "same_model_and_checkpoint": True,
            "options_per_query": 4,
            "target_examples": len(examples),
            "unique_speakers": len({row["speaker_id"] for row in examples}),
            "unique_chapters": len({row["chapter_id"] for row in examples}),
            "unique_target_media": len({row["audio_sha256"] for row in examples}),
            "unique_option_texts": len(unique_option_texts),
            "option_texts_over_runtime_64_token_limit": over_limit,
            "maximum_option_tokens_before_truncation": maximum_tokens,
            "truncation_by_condition": truncation_by_condition,
            "hardness_summary": _hardness_summary(examples),
        },
        "metrics": metrics,
        "paired_speaker_bootstrap": paired,
        "prediction_files": prediction_files,
        "runtime": {
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "model_load_seconds": load_seconds,
            "paired_inference_seconds": inference_seconds,
            "audio_encoder_calls": runtime.audio_encoder_calls,
            "peak_cuda_memory_bytes": (
                torch.cuda.max_memory_allocated() if device == "cuda" else 0
            ),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": importlib.metadata.version("transformers"),
            "training_or_calibration_performed": False,
        },
    }
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    args = _args()
    report = evaluate(
        dataset_dir=args.dataset_dir,
        bundle=args.bundle,
        baseline_run_report=args.baseline_run_report,
        legacy_reference_report=args.legacy_reference_report,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(json.dumps(report["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
