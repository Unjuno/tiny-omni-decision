"""Paired frozen-runtime evaluation on random and hard LibriSpeech choices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    probabilities = np.asarray([row["probabilities"] for row in rows], dtype=np.float64)
    targets = np.asarray([row["target_index"] for row in rows], dtype=np.int64)
    if probabilities.shape != (len(rows), 4) or not np.isfinite(probabilities).all():
        raise ValueError("expected finite four-option probabilities")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("runtime probabilities are not normalized")
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    one_hot = np.eye(4, dtype=np.float64)[targets]
    ece = 0.0
    bin_counts = []
    for index in range(15):
        low, high = index / 15, (index + 1) / 15
        mask = (confidence >= low) & (
            confidence < high if index < 14 else confidence <= high
        )
        bin_counts.append(int(mask.sum()))
        if mask.any():
            ece += mask.mean() * abs(float(correct[mask].mean() - confidence[mask].mean()))
    target_prob = probabilities[np.arange(len(rows)), targets]
    return {
        "count": len(rows),
        "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.maximum(target_prob, 1e-12)).mean()),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece_15_bins": float(ece),
        "ece_bin_counts": bin_counts,
        "mean_confidence": float(confidence.mean()),
    }


def _paired_speaker_bootstrap(
    examples: list[dict[str, Any]],
    predictions: dict[str, list[dict[str, Any]]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    speakers = sorted({row["speaker_id"] for row in examples})
    by_speaker: dict[str, dict[str, list[dict[str, Any]]]] = {
        speaker: {condition: [] for condition in predictions} for speaker in speakers
    }
    for condition, rows in predictions.items():
        by_id = {row["sample_id"]: row for row in rows}
        for example in examples:
            by_speaker[example["speaker_id"]][condition].append(by_id[example["id"]])
    rng = np.random.default_rng(seed)
    metrics = ("accuracy", "nll", "brier", "ece_15_bins")
    values: dict[str, list[float]] = {key: [] for key in metrics}
    for _ in range(replicates):
        sampled = rng.choice(speakers, size=len(speakers), replace=True)
        sampled_rows = {
            condition: [row for speaker in sampled for row in by_speaker[speaker][condition]]
            for condition in predictions
        }
        random_metrics = _metric_summary(sampled_rows["random_distractors"])
        hard_metrics = _metric_summary(sampled_rows["hard_distractors"])
        for metric in values:
            values[metric].append(hard_metrics[metric] - random_metrics[metric])
    intervals = {}
    for metric, samples in values.items():
        samples.sort()
        intervals[metric] = {
            "mean_difference": float(np.mean(samples)),
            "percentile_95_ci": [
                samples[math.floor(0.025 * (replicates - 1))],
                samples[math.floor(0.975 * (replicates - 1))],
            ],
        }
    return {
        "unit": "speaker ID; all rows of sampled speaker retained",
        "speaker_groups": len(speakers),
        "replicates": replicates,
        "seed": seed,
        "low_power": len(speakers) < 200,
        "difference_direction": "hard_distractors minus random_distractors",
        "metrics": intervals,
    }


def _write_pcm16_wav(source: Path, destination: Path, expected_sha256: str) -> str:
    if _sha256(source) != expected_sha256:
        raise ValueError(f"source audio SHA-256 mismatch: {source}")
    samples = []
    with av.open(str(source)) as container:
        if not container.streams.audio:
            raise ValueError(f"source has no audio stream: {source}")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16_000)
        for frame in container.decode(audio=0):
            samples.extend(resampler.resample(frame))
        samples.extend(resampler.resample(None))
    if not samples:
        raise ValueError(f"source has no decoded audio samples: {source}")
    pcm = np.concatenate([frame.to_ndarray().reshape(-1) for frame in samples])
    raw = np.ascontiguousarray(pcm, dtype="<i2").tobytes()
    with wave.open(str(destination), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(raw)
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--pair-dir", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--baseline-run-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--audio-batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    started = datetime.now(UTC)
    wall_started = time.perf_counter()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {output}")
    if args.audio_batch_size != 8:
        raise ValueError("use the bundle's fixed reference audio batch size of 8")
    if args.bootstrap_replicates < 100:
        raise ValueError("speaker bootstrap needs at least 100 replicates")

    pair_dir = args.pair_dir.resolve(strict=True)
    metadata = json.loads((pair_dir / "metadata.json").read_text(encoding="utf-8"))
    random_path = pair_dir / "random-paired.jsonl"
    hard_path = pair_dir / "hard-negative.jsonl"
    if _sha256(random_path) != metadata["random_paired_sha256"]:
        raise ValueError("paired random corpus hash mismatch")
    if _sha256(hard_path) != metadata["hard_negative_sha256"]:
        raise ValueError("hard-negative corpus hash mismatch")
    random_lines = random_path.read_text(encoding="utf-8").splitlines()
    hard_lines = hard_path.read_text(encoding="utf-8").splitlines()
    random_rows = [json.loads(line) for line in random_lines]
    hard_rows = [json.loads(line) for line in hard_lines]
    if len(random_rows) != len(hard_rows) or not random_rows:
        raise ValueError("paired corpora must have the same nonzero row count")
    examples = []
    for random_row, hard_row in zip(random_rows, hard_rows, strict=True):
        for field in ("id", "target", "source_record_id"):
            if random_row[field] != hard_row[field]:
                raise ValueError(f"paired row {field} mismatch")
        random_target_index = random_row["options"].index(random_row["target"])
        hard_target_index = hard_row["options"].index(hard_row["target"])
        if random_target_index != hard_target_index:
            raise ValueError("paired target option position mismatch")
        if random_row["media"][0]["sha256"] != hard_row["media"][0]["sha256"]:
            raise ValueError("paired audio identity mismatch")
        source_id = random_row["source_record_id"].split("-")
        examples.append(
            {
                "id": random_row["id"],
                "speaker_id": source_id[0],
                "chapter_id": source_id[1],
                "random": random_row,
                "hard": hard_row,
                "target_index": random_row["options"].index(random_row["target"]),
            }
        )

    bundle = args.bundle.resolve(strict=True)
    manifest_path = bundle / "bundle-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify_bundle(bundle, manifest)
    baseline_path = args.baseline_run_report.resolve(strict=True)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline.get("status") != "complete_frozen_audio_multiquery_development_experiment":
        raise ValueError("unexpected baseline run report")
    if baseline["model"]["readout_state_dict_sha256"] != manifest["models"]["readout"]["sha256"]:
        raise ValueError("runtime bundle is not the baseline-selected readout")
    if (
        baseline.get("test_split_loaded") is not False
        or baseline.get("sealed_audit_loaded") is not False
    ):
        raise ValueError("baseline report indicates test or sealed audit access")

    output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    runtime_started = time.perf_counter()
    runtime = SpeechCommandsMultiQueryRuntime(
        bundle / "models", bundle / "readout" / "best-readout.pt", device=device,
        audio_cache_entries=0,
    )
    load_seconds = time.perf_counter() - runtime_started
    predictions: dict[str, list[dict[str, Any]]] = {
        "random_distractors": [],
        "hard_distractors": [],
    }
    inference_started = time.perf_counter()
    artifact_root = args.artifact_root.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="tmp-wav-", dir=output) as temp_dir:
        temp_root = Path(temp_dir)
        for start in range(0, len(examples), args.audio_batch_size):
            batch = examples[start : start + args.audio_batch_size]
            wav_paths = []
            pcm_hashes = []
            queries_by_audio = []
            for slot, example in enumerate(batch):
                row = example["random"]
                source = (artifact_root / row["media"][0]["path"]).resolve(strict=True)
                if artifact_root not in source.parents:
                    raise ValueError("audio path escapes the pinned artifact root")
                wav_path = temp_root / f"slot-{slot}.wav"
                pcm_hashes.append(_write_pcm16_wav(source, wav_path, row["media"][0]["sha256"]))
                wav_paths.append(wav_path)
                queries_by_audio.append(
                    [
                        DecisionQuery(row["question"], tuple(row["options"])),
                        DecisionQuery(
                            example["hard"]["question"],
                            tuple(example["hard"]["options"]),
                        ),
                    ]
                )
            result_batch = runtime.decide_batch(wav_paths, queries_by_audio)
            for example, pcm_hash, result_pair in zip(batch, pcm_hashes, result_batch, strict=True):
                for condition, row, result in zip(
                    ("random_distractors", "hard_distractors"),
                    (example["random"], example["hard"]),
                    result_pair,
                    strict=True,
                ):
                    predicted_index = int(result.predicted_index)
                    predictions[condition].append(
                        {
                            "sample_id": row["id"],
                            "speaker_id": example["speaker_id"],
                            "chapter_id": example["chapter_id"],
                            "audio_sha256": row["media"][0]["sha256"],
                            "pcm16_sha256": pcm_hash,
                            "condition": condition,
                            "options": row["options"],
                            "target": row["target"],
                            "target_index": example["target_index"],
                            "prediction_index": predicted_index,
                            "prediction": row["options"][predicted_index],
                            "logits": result.option_logits.float().tolist(),
                            "probabilities": result.probabilities.float().tolist(),
                        }
                    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started
    metrics = {condition: _metric_summary(rows) for condition, rows in predictions.items()}
    prediction_files = {}
    for condition, rows in predictions.items():
        path = output / f"{condition}-predictions.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
        prediction_files[condition] = {"path": str(path), "sha256": _sha256(path)}
    examples_for_bootstrap = [
        {"id": example["id"], "speaker_id": example["speaker_id"]} for example in examples
    ]
    bootstrap = _paired_speaker_bootstrap(
        examples_for_bootstrap, predictions, replicates=args.bootstrap_replicates, seed=args.seed
    )
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
        cwd=Path(__file__).resolve().parents[2],
    ).stdout.strip()
    report = {
        "status": "complete_frozen_paired_librispeech_dev_other_diagnostic",
        "scope": (
            "Exposed read-audiobook transcript-choice development diagnostic; "
            "not broad audio or blind quality evidence."
        ),
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "source_commit": source_commit,
        "runner_sha256": _sha256(Path(__file__).resolve()),
        "candidate_metadata_sha256": _sha256(pair_dir / "metadata.json"),
        "candidate_metadata": metadata,
        "model": {
            "bundle_id": manifest["bundle_id"],
            "bundle_manifest_sha256": _sha256(manifest_path),
            "baseline_run_report_sha256": _sha256(baseline_path),
            "readout_sha256": manifest["models"]["readout"]["sha256"],
            "total_parameters": manifest["total_parameters"],
        },
        "evaluation": {
            "examples_per_condition": len(examples),
            "unique_speakers": len({example["speaker_id"] for example in examples}),
            "unique_chapters": len({example["chapter_id"] for example in examples}),
            "audio_encoder_batch_size": args.audio_batch_size,
            "seed": args.seed,
            "device": str(device),
            "paired_conditions": ["random_distractors", "hard_distractors"],
            "same_ids_targets_audio_and_target_positions": True,
            "sealed_audit_loaded": False,
            "official_test_data_loaded": False,
            "training_or_calibration_performed": False,
        },
        "runtime": {
            "load_seconds": load_seconds,
            "paired_inference_seconds": inference_seconds,
            "total_seconds": time.perf_counter() - wall_started,
            "peak_vram_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            ),
        },
        "metrics": metrics,
        "paired_speaker_bootstrap": bootstrap,
        "prediction_files": prediction_files,
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"report": str(report_path), "metrics": metrics, "runtime": report["runtime"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
