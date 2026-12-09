"""Evaluate fixed LibriSpeech multi-task audio heads on paired hard/random options.

This is a frozen-checkpoint diagnostic: it performs no training, calibration,
or checkpoint selection. It intentionally evaluates every supplied item.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, WhisperFeatureExtractor, WhisperModel

from tiny_omni_decision.multitask_audio import SharedAudioTextDecision


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    pred = probabilities.argmax(axis=1)
    correct = pred == targets
    conf = probabilities.max(axis=1)
    ece = 0.0
    for i in range(15):
        low, high = i / 15, (i + 1) / 15
        mask = (conf >= low) & (conf < high if i < 14 else conf <= high)
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean() - conf[mask].mean()))
    one_hot = np.eye(probabilities.shape[1])[targets]
    return {
        "count": int(len(targets)),
        "accuracy": float(correct.mean()),
        "nll": float(
            -np.log(np.maximum(probabilities[np.arange(len(targets)), targets], 1e-12)).mean()
        ),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece_15_bins": float(ece),
    }


def paired_bootstrap(
    speakers: list[str], targets: np.ndarray, outputs: dict[str, np.ndarray], *, seed: int = 17
) -> dict[str, Any]:
    unique = sorted(set(speakers))
    grouped = {
        speaker: [i for i, value in enumerate(speakers) if value == speaker] for speaker in unique
    }
    rng = np.random.default_rng(seed)
    comparisons = (("multitask_minus_ce", "multitask", "ce"),)
    samples = {
        name: {key: [] for key in ("accuracy", "nll", "brier")} for name, _, _ in comparisons
    }
    for _ in range(10_000):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        indices = [index for speaker in chosen for index in grouped[str(speaker)]]
        y = targets[indices]
        for name, left, right in comparisons:
            for arm in (left, right):
                p = outputs[arm][indices]
                pred = p.argmax(axis=1)
                corr = (pred == y).astype(np.float64)
                nll = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12))
                brier = np.square(p - np.eye(p.shape[1])[y]).sum(axis=1)
                samples[name].setdefault(f"_{arm}", []).append(
                    (corr.mean(), nll.mean(), brier.mean())
                )
    result: dict[str, Any] = {
        "unit": "speaker",
        "groups": len(unique),
        "replicates": 10_000,
        "seed": seed,
        "comparisons": {},
    }
    for name, left, right in comparisons:
        lvals = np.asarray(samples[name].pop(f"_{left}"))
        rvals = np.asarray(samples[name].pop(f"_{right}"))
        diffs = lvals - rvals
        result["comparisons"][name] = {
            metric: {
                "mean_difference": float(diffs[:, j].mean()),
                "percentile_95_ci": [float(v) for v in np.quantile(diffs[:, j], [0.025, 0.975])],
            }
            for j, metric in enumerate(("accuracy", "nll", "brier"))
        }
    return result


def read_examples(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def decode_audio(path: Path) -> tuple[np.ndarray, int]:
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16_000)
        chunks = []
        for frame in container.decode(stream):
            chunks.extend(resampler.resample(frame))
        chunks.extend(resampler.resample(None))
        waveform = np.concatenate([chunk.to_ndarray().reshape(-1) for chunk in chunks])
    return waveform, len(waveform)


def extract_features(
    rows: list[dict[str, Any]], dataset: Path, audio_dir: Path, text_dir: Path, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    audio_model = WhisperModel.from_pretrained(audio_dir, local_files_only=True).eval().to(device)
    audio_processor = WhisperFeatureExtractor.from_pretrained(audio_dir, local_files_only=True)
    audio_features: dict[str, torch.Tensor] = {}
    lengths: dict[str, int] = {}
    t0 = time.perf_counter()
    for start in range(0, len(rows), 4):
        batch = rows[start : start + 4]
        waveforms = []
        for row in batch:
            waveform, length = decode_audio(dataset / row["audio_path"])
            if length <= 0 or length > audio_processor.n_samples:
                raise ValueError(f"invalid audio length for {row['id']}: {length}")
            waveforms.append(waveform)
            lengths[row["id"]] = length
        inputs = audio_processor(
            waveforms,
            sampling_rate=16_000,
            padding="max_length",
            max_length=audio_processor.n_samples,
            truncation=True,
            return_tensors="pt",
        ).input_features.to(device)
        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden = audio_model.encoder(inputs).last_hidden_state
            else:
                hidden = audio_model.encoder(inputs).last_hidden_state
        for index, row in enumerate(batch):
            token_count = min(hidden.shape[1], max(1, math.ceil(lengths[row["id"]] / 320)))
            audio_features[row["id"]] = (
                hidden[index, :token_count].detach().to("cpu", dtype=torch.float16)
            )
    audio_seconds = time.perf_counter() - t0
    del audio_model, audio_processor
    if device.type == "cuda":
        torch.cuda.empty_cache()

    texts = sorted(
        {
            text
            for row in rows
            for condition in ("random_distractors", "hard_distractors")
            for text in row["options_by_condition"][condition]
        }
    )
    tokenizer = AutoTokenizer.from_pretrained(text_dir, local_files_only=True)
    text_model = AutoModel.from_pretrained(text_dir, local_files_only=True).eval().to(device)
    text_features: dict[str, torch.Tensor] = {}
    t1 = time.perf_counter()
    for start in range(0, len(texts), 64):
        batch = texts[start : start + 64]
        encoded = tokenizer(
            [f"Candidate answer: {text}." for text in batch],
            padding=True,
            truncation=False,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            hidden = text_model(**encoded).last_hidden_state
        for index, text in enumerate(batch):
            token_count = int(encoded["attention_mask"][index].sum())
            text_features[text] = (
                hidden[index, :token_count].detach().to("cpu", dtype=torch.float16)
            )
    text_seconds = time.perf_counter() - t1
    del tokenizer, text_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return (
        audio_features,
        text_features,
        {
            "audio_seconds": audio_seconds,
            "text_seconds": text_seconds,
            "audio_assets": len(audio_features),
            "candidate_texts": len(text_features),
        },
    )


def collate(
    rows: list[dict[str, Any]],
    condition: str,
    audio: dict[str, torch.Tensor],
    text: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    batch = len(rows)
    max_audio = max(audio[row["id"]].shape[0] for row in rows)
    max_text = max(
        text[option].shape[0] for row in rows for option in row["options_by_condition"][condition]
    )
    x_audio = torch.zeros(batch, max_audio, 384, dtype=torch.float32)
    x_audio_mask = torch.zeros(batch, max_audio, dtype=torch.bool)
    x_text = torch.zeros(batch, 4, max_text, 384, dtype=torch.float32)
    x_text_mask = torch.zeros(batch, 4, max_text, dtype=torch.bool)
    for i, row in enumerate(rows):
        af = audio[row["id"]].float()
        x_audio[i, : len(af)] = af
        x_audio_mask[i, : len(af)] = True
        for j, option in enumerate(row["options_by_condition"][condition]):
            tf = text[option].float()
            x_text[i, j, : len(tf)] = tf
            x_text_mask[i, j, : len(tf)] = True
    return x_audio.to(device), x_text.to(device), x_audio_mask.to(device), x_text_mask.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audio-model", type=Path, required=True)
    parser.add_argument("--text-model", type=Path, required=True)
    parser.add_argument("--ce-checkpoint", type=Path, required=True)
    parser.add_argument("--multitask-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = read_examples(args.dataset / "evaluation-examples.jsonl")
    if (
        len(rows) != 352
        or len({row["id"] for row in rows}) != 352
        or len({row["speaker_id"] for row in rows}) != 352
    ):
        raise ValueError("fixed cohort integrity check failed")
    audio, text, extraction = extract_features(
        rows, args.dataset, args.audio_model, args.text_model, device
    )
    targets = np.asarray([int(row["target_index"]) for row in rows])
    speakers = [str(row["speaker_id"]) for row in rows]
    models = {}
    for name, checkpoint in (("ce", args.ce_checkpoint), ("multitask", args.multitask_checkpoint)):
        model = SharedAudioTextDecision(384, 384, width=128, heads=4, phoneme_classes=44).to(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        models[name] = model
    report: dict[str, Any] = {
        "scope": (
            "fixed-checkpoint inference only; no training, calibration, checkpoint selection, "
            "or sealed-audit access"
        ),
        "dataset_sha256": sha256(args.dataset / "evaluation-examples.jsonl"),
        "items": len(rows),
        "unique_speakers": len(set(speakers)),
        "feature_extraction": extraction,
        "checkpoints": {
            "ce": {"sha256": sha256(args.ce_checkpoint)},
            "multitask": {"sha256": sha256(args.multitask_checkpoint)},
        },
        "conditions": {},
    }
    outputs_hard = {}
    for condition in ("random_distractors", "hard_distractors"):
        arm_probs: dict[str, np.ndarray] = {}
        for name, model in models.items():
            all_logits = []
            all_probs = []
            with torch.inference_mode():
                for start in range(0, len(rows), 16):
                    current = rows[start : start + 16]
                    inputs = collate(current, condition, audio, text, device)
                    logits, _ = model(*inputs)
                    all_logits.extend(logits.float().cpu().tolist())
                    all_probs.extend(torch.softmax(logits.float(), dim=-1).cpu().tolist())
            probabilities = np.asarray(all_probs, dtype=np.float64)
            arm_probs[name] = probabilities
            report["conditions"].setdefault(condition, {})[name] = metrics(targets, probabilities)
            out_path = args.output / f"{name}-{condition}-predictions.jsonl"
            with out_path.open("w", encoding="utf-8") as stream:
                for row, logits, probs in zip(rows, all_logits, all_probs, strict=True):
                    stream.write(
                        json.dumps(
                            {
                                "id": row["id"],
                                "speaker_id": row["speaker_id"],
                                "target": int(row["target_index"]),
                                "logits": logits,
                                "probabilities": probs,
                                "prediction": int(np.argmax(probs)),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        if condition == "hard_distractors":
            outputs_hard = arm_probs
    report["paired_speaker_bootstrap_hard"] = paired_bootstrap(speakers, targets, outputs_hard)
    report["runtime"] = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
