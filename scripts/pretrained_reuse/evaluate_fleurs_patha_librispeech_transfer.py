"""Inference-only FLEURS Path A transfer check on pinned LibriSpeech dev-clean.

Loads only frozen, hash-pinned encoders and existing checkpoints. It does not
fit, calibrate, select, or update any model. The LibriSpeech source is admitted
for evaluation only by the repository candidate manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import platform
import random
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from transformers import WhisperFeatureExtractor

from scripts.pretrained_reuse.fit_fleurs_transcript_patha import (
    BATCH_SIZE,
    _aggregate_groups,
    _audio_chunk_features,
    _build_rows,
    _encode_texts,
    _load_feature_models,
    _predict,
)
from scripts.pretrained_reuse.fleurs_patha_support import (
    SAMPLE_RATE,
    chunk_waveform,
    metric_summary,
)
from tiny_omni_decision.audio_runtime import PAIR_FEATURE_SIZE, READOUT_HIDDEN_SIZE
from tiny_omni_decision.dataset import sha256_file
from tiny_omni_decision.decision import FrozenFeatureCandidateScorer

CONDITIONS = ("random_distractors", "hard_distractors")
EXPECTED_ARCHIVE_SHA256 = "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3"
QUESTION = "Which exact transcript matches the spoken audio?"


def prepare_examples(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError("LibriSpeech evaluation manifest is empty")
    seen_ids: set[str] = set()
    seen_audio: set[str] = set()
    prepared = []
    speakers = set()
    chapters = set()
    for index, row in enumerate(rows):
        sample_id = str(row["id"])
        audio_path = str(row["audio_path"])
        if sample_id in seen_ids or audio_path in seen_audio:
            raise ValueError("duplicate LibriSpeech sample or audio identity")
        seen_ids.add(sample_id)
        seen_audio.add(audio_path)
        if not audio_path.startswith("LibriSpeech/dev-clean/"):
            raise ValueError("evaluation row escaped the pinned dev-clean split")
        speaker = str(row["speaker_id"])
        chapter = str(row["chapter_id"])
        if sample_id.split("-")[0] != speaker or sample_id.split("-")[1] != chapter:
            raise ValueError("sample ID and speaker/chapter metadata disagree")
        options_by_condition = row["options_by_condition"]
        if set(options_by_condition) != set(CONDITIONS):
            raise ValueError("unexpected distractor conditions")
        target = int(row["target_index"])
        target_text = str(row["text"])
        for condition in CONDITIONS:
            options = options_by_condition[condition]
            if (
                len(options) != 4
                or len(set(options)) != 4
                or target not in range(4)
                or options[target] != target_text
            ):
                raise ValueError("invalid four-choice row or target alignment")
        speakers.add(speaker)
        chapters.add(chapter)
        prepared.append(
            {
                "audio_file": Path(audio_path).name,
                "audio_path": audio_path,
                "sentence_id": index,
                "question": str(row["question"]),
                "options_by_condition": options_by_condition,
                "target_index": target,
                "speaker_id": speaker,
                "chapter_id": chapter,
            }
        )
    if len(speakers) != 40 or len(chapters) != 97 or len(prepared) != 1938:
        raise ValueError("fixed LibriSpeech evaluation counts differ from the audited set")
    return prepared, {
        "examples": len(prepared),
        "unique_audio": len(seen_audio),
        "speakers": len(speakers),
        "chapters": len(chapters),
        "ordered_sample_id_sha256": hashlib.sha256(
            "\n".join(str(row["id"]) for row in rows).encode("utf-8")
        ).hexdigest(),
    }


def _decode_flac(payload: bytes) -> np.ndarray:
    with av.open(io.BytesIO(payload), format="flac") as container:
        if len(container.streams.audio) != 1:
            raise ValueError("expected exactly one audio stream per LibriSpeech FLAC")
        stream = container.streams.audio[0]
        if stream.rate != SAMPLE_RATE or stream.codec_context.channels != 1:
            raise ValueError("LibriSpeech FLAC is not 16-kHz mono")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in container.decode(stream):
            chunks.extend(output.to_ndarray().reshape(-1) for output in resampler.resample(frame))
        chunks.extend(output.to_ndarray().reshape(-1) for output in resampler.resample(None))
    waveform = np.concatenate(chunks).astype(np.float32, copy=False)
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("empty or non-finite decoded audio")
    return waveform


def extract_audio_features(
    archive_path: Path,
    examples: list[dict[str, Any]],
    encoder: torch.nn.Module,
    processor: WhisperFeatureExtractor,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    required = {row["audio_path"]: row["audio_file"] for row in examples}
    if len(required) != len(examples):
        raise ValueError("archive paths are not unique")
    found: set[str] = set()
    chunks: list[tuple[str, np.ndarray]] = []
    weighted: dict[str, tuple[np.ndarray, int]] = {}
    encoded_chunks = 0
    started = time.perf_counter()

    def flush() -> None:
        nonlocal encoded_chunks
        if not chunks:
            return
        features = _audio_chunk_features(chunks, encoder, processor, device)
        encoded_chunks += len(chunks)
        for name, (sum_vector, token_count) in features.items():
            previous_sum, previous_count = weighted.get(
                name, (np.zeros(sum_vector.shape, dtype=np.float64), 0)
            )
            weighted[name] = (
                previous_sum + sum_vector.astype(np.float64),
                previous_count + int(token_count),
            )
        chunks.clear()
        print(f"[audio] encoded_chunks={encoded_chunks}", flush=True)

    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile() or member.name not in required:
                continue
            if member.name in found:
                raise ValueError(f"duplicate audio asset in pinned archive: {member.name}")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"failed to read {member.name}")
            waveform = _decode_flac(stream.read())
            found.add(member.name)
            name = required[member.name]
            chunks.extend((name, chunk) for chunk in chunk_waveform(waveform))
            if len(chunks) >= batch_size:
                flush()
    flush()
    missing = set(required) - found
    if missing:
        raise ValueError(f"pinned archive lacks {len(missing)} requested FLAC files")
    result = {name: (total / count).astype(np.float32) for name, (total, count) in weighted.items()}
    if len(result) != len(examples):
        raise ValueError("extracted feature count differs from evaluation rows")
    return result, {
        "recordings": len(result),
        "encoded_chunks": encoded_chunks,
        "seconds": time.perf_counter() - started,
        "pooling": "Whisper encoder token mean per <=30s chunk, duration-weighted across chunks",
    }


def _load_checkpoint(path: Path, device: torch.device) -> FrozenFeatureCandidateScorer:
    model = FrozenFeatureCandidateScorer(PAIR_FEATURE_SIZE, READOUT_HIDDEN_SIZE).to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def speaker_cluster_bootstrap(
    probabilities: np.ndarray,
    targets: np.ndarray,
    speakers: np.ndarray,
    *,
    replicates: int = 5_000,
    seed: int = 17,
) -> dict[str, Any]:
    speaker_ids = sorted(set(speakers.tolist()))
    if len(speaker_ids) != 40:
        raise ValueError("expected 40 audited speaker clusters")
    indices = {speaker: np.flatnonzero(speakers == speaker) for speaker in speaker_ids}
    rng = random.Random(seed)
    values = {"accuracy": [], "nll": [], "brier": [], "ece_15": []}
    for _ in range(replicates):
        chosen = [rng.choice(speaker_ids) for _ in speaker_ids]
        sample = np.concatenate([indices[speaker] for speaker in chosen])
        summary = metric_summary(probabilities[sample], targets[sample])
        for metric in values:
            values[metric].append(summary[metric])
    return {
        "resampling_unit": "target speaker; paired sample IDs retained within each speaker",
        "clusters": len(speaker_ids),
        "replicates": replicates,
        "seed": seed,
        "percentile_95_ci": {
            metric: [float(np.quantile(series, 0.025)), float(np.quantile(series, 0.975))]
            for metric, series in values.items()
        },
        "limitation": "Does not fully account for distractor-text reuse across target speakers.",
    }


def paired_speaker_bootstrap(
    random_probabilities: np.ndarray,
    hard_probabilities: np.ndarray,
    targets: np.ndarray,
    speakers: np.ndarray,
    *,
    replicates: int = 2_000,
    seed: int = 17,
) -> dict[str, Any]:
    speaker_ids = sorted(set(speakers.tolist()))
    if len(speaker_ids) != 40 or random_probabilities.shape != hard_probabilities.shape:
        raise ValueError("paired speaker bootstrap inputs are inconsistent")
    if len(targets) != len(speakers) or len(targets) != len(random_probabilities):
        raise ValueError("paired speaker bootstrap row counts are inconsistent")
    indices = {speaker: np.flatnonzero(speakers == speaker) for speaker in speaker_ids}
    rng = random.Random(seed)
    deltas = {"accuracy": [], "nll": [], "brier": [], "ece_15": []}
    for _ in range(replicates):
        chosen = [rng.choice(speaker_ids) for _ in speaker_ids]
        sample = np.concatenate([indices[speaker] for speaker in chosen])
        random_metrics = metric_summary(random_probabilities[sample], targets[sample])
        hard_metrics = metric_summary(hard_probabilities[sample], targets[sample])
        for metric in deltas:
            deltas[metric].append(hard_metrics[metric] - random_metrics[metric])
    return {
        "resampling_unit": "target speaker; same sampled speakers for both conditions",
        "clusters": len(speaker_ids),
        "replicates": replicates,
        "seed": seed,
        "hard_minus_random_percentile_95_ci": {
            metric: [float(np.quantile(series, 0.025)), float(np.quantile(series, 0.975))]
            for metric, series in deltas.items()
        },
        "limitation": "Does not fully account for distractor-text reuse across target speakers.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--new-joint-checkpoint", type=Path, required=True)
    parser.add_argument("--old-joint-checkpoint", type=Path, required=True)
    parser.add_argument("--new-text-only-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-examples-sha256", required=True)
    parser.add_argument("--expected-new-joint-sha256", required=True)
    parser.add_argument("--expected-old-joint-sha256", required=True)
    parser.add_argument("--expected-new-text-only-sha256", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--limit", type=int, help="small smoke only; never use for final metrics")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if sha256_file(args.archive.resolve(strict=True)) != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("LibriSpeech dev-clean archive SHA-256 mismatch")
    if sha256_file(args.examples.resolve(strict=True)) != args.expected_examples_sha256:
        raise ValueError("evaluation example manifest SHA-256 mismatch")
    for label, path, expected in (
        ("new joint", args.new_joint_checkpoint, args.expected_new_joint_sha256),
        ("old joint", args.old_joint_checkpoint, args.expected_old_joint_sha256),
        ("new text only", args.new_text_only_checkpoint, args.expected_new_text_only_sha256),
    ):
        if sha256_file(path.resolve(strict=True)) != expected:
            raise ValueError(f"{label} checkpoint SHA-256 mismatch")
    bundle_manifest_path = args.bundle / "bundle-manifest.json"
    bundle_manifest = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
    files = {item["path"]: item for item in bundle_manifest["files"]}
    for relpath, expected in (
        (
            "models/audio-whisper-tiny/model.safetensors",
            "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395",
        ),
        (
            "models/text-minilm-en/model.safetensors",
            "cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433",
        ),
    ):
        path = args.bundle / relpath
        if relpath not in files or files[relpath]["sha256"] != expected:
            raise ValueError(f"unexpected encoder revision in bundle manifest: {relpath}")
        if sha256_file(path.resolve(strict=True)) != expected:
            raise ValueError(f"encoder file hash mismatch: {relpath}")

    examples, cohort = prepare_examples(args.examples)
    if args.limit is not None:
        if args.limit < 1 or args.limit >= len(examples):
            raise ValueError("smoke limit must be between 1 and full cohort size - 1")
        examples = examples[: args.limit]
        cohort["smoke_limit"] = args.limit
    device = torch.device(args.device)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC)
    wall_started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    audio_model, processor, text_model, tokenizer, audio_parameters, text_parameters = (
        _load_feature_models(args.bundle / "models", device)
    )
    audio_features, audio_report = extract_audio_features(
        args.archive.resolve(strict=True), examples, audio_model.encoder, processor, device
    )
    texts = [f"Question: {QUESTION}"]
    for row in examples:
        for condition in CONDITIONS:
            texts.extend(
                f"Candidate answer: {option}."
                for option in row["options_by_condition"][condition]
            )
    text_features, text_report = _encode_texts(texts, tokenizer, text_model, device)
    del audio_model, text_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    import scripts.pretrained_reuse.fit_fleurs_transcript_patha as fitter

    fitter.CONDITIONS = CONDITIONS
    rows = _build_rows(examples, audio_features, text_features, audio_enabled=True)
    zero_rows = _build_rows(examples, audio_features, text_features, audio_enabled=False)
    checkpoints = {
        "oov_joint_selected": (args.new_joint_checkpoint, rows),
        "oov_joint_zero_audio": (args.new_joint_checkpoint, zero_rows),
        "oov_text_only_selected": (args.new_text_only_checkpoint, zero_rows),
        "prior_joint_reference": (args.old_joint_checkpoint, rows),
    }
    per_arm = {}
    bootstrap_metrics = {}
    score_arrays = {}
    speaker_ids = np.asarray([row["speaker_id"] for row in examples])
    target_ids = np.asarray([row["target_index"] for row in examples], dtype=np.int64)
    prediction_path = args.output_dir / "predictions.jsonl"
    serialized = []
    for arm, (checkpoint, arm_rows) in checkpoints.items():
        model = _load_checkpoint(checkpoint, device)
        logits = _predict(model, arm_rows, device)
        metrics = _aggregate_groups(arm_rows, logits)
        per_arm[arm] = {condition: value["metrics"] for condition, value in metrics.items()}
        score_arrays[arm] = {
            condition: value["probabilities"] for condition, value in metrics.items()
        }
        if args.limit is None:
            bootstrap_metrics[arm] = {
                condition: speaker_cluster_bootstrap(
                    value["probabilities"],
                    value["targets"],
                    speaker_ids,
                    replicates=2_000,
                )
                for condition, value in metrics.items()
            }
        for condition, values in arm_rows.items():
            probabilities = torch.softmax(torch.from_numpy(logits[condition]), dim=-1).numpy()
            for index, row in enumerate(examples):
                serialized.append(
                    {
                        "arm": arm,
                        "condition": condition,
                        "sample_id": row["audio_path"].rsplit("/", 1)[-1].removesuffix(".flac"),
                        "speaker_id": row["speaker_id"],
                        "chapter_id": row["chapter_id"],
                        "target_index": int(values["targets"][index]),
                        "prediction_index": int(np.argmax(probabilities[index])),
                        "options": values["options"][index],
                        "probabilities": probabilities[index].tolist(),
                    }
                )
        del model
    if args.limit is None:
        paired_bootstrap = {
            arm: paired_speaker_bootstrap(
                score_arrays[arm]["random_distractors"],
                score_arrays[arm]["hard_distractors"],
                target_ids,
                speaker_ids,
            )
            for arm in checkpoints
        }
    else:
        paired_bootstrap = None
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with prediction_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in serialized:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    report = {
        "status": (
            "smoke_complete"
            if args.limit is not None
            else "inference_only_cross_corpus_evaluation_complete"
        ),
        "scope": (
            "FLEURS Path A checkpoints evaluated once on exposed LibriSpeech dev-clean "
            "hard-negative task; no fitting/calibration/selection"
        ),
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "wall_seconds": time.perf_counter() - wall_started,
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "av": av.__version__,
        "cuda_runtime": torch.version.cuda,
        "peak_vram_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "cohort": cohort,
        "audio_feature_extraction": audio_report,
        "text_feature_extraction": text_report,
        "encoders": {
            "audio_parameters": audio_parameters,
            "text_parameters": text_parameters,
            "audio_revision": "openai/whisper-tiny@169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
            "text_revision": (
                "sentence-transformers/paraphrase-MiniLM-L3-v2@"
                "4ca70771034acceecb2e72475f72050fcdde4ddc"
            ),
        },
        "model_metrics": per_arm,
        "speaker_cluster_bootstrap": bootstrap_metrics if args.limit is None else None,
        "paired_hard_minus_random_bootstrap": paired_bootstrap,
        "input_sha256": {
            "examples": sha256_file(args.examples),
            "archive": sha256_file(args.archive),
            "bundle_manifest": sha256_file(bundle_manifest_path),
            "new_joint_checkpoint": sha256_file(args.new_joint_checkpoint),
            "old_joint_checkpoint": sha256_file(args.old_joint_checkpoint),
            "new_text_only_checkpoint": sha256_file(args.new_text_only_checkpoint),
        },
        "prediction_sha256": sha256_file(prediction_path),
        "sealed_audit_accessed": False,
        "official_librispeech_test_accessed": False,
        "checkpoint_updated": False,
        "training_performed": False,
    }
    report_path = args.output_dir / "evaluation-report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
