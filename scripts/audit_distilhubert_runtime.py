"""Pin, load, hash, and CPU-smoke the compact DistilHuBERT speech encoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

REPO_ID = "ntu-spml/distilhubert"
REVISION = "fa87d96265d6b7af66e112faff6ff44df419cec9"
WEIGHT_FILE = "model.safetensors"
WEIGHT_BYTES = 93_973_272
WEIGHT_SHA256 = "77ad8f985c97750d8d27d6950c917800d80732a141370bf316058bded71a6cbe"
LICENSE = "Apache-2.0"
PRETRAINING_DATASET = "LibriSpeech ASR"
VIDEOPRISM_B_PARAMETERS = 114_365_184


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_weight_file(path: Path) -> str:
    if not path.is_file() or path.stat().st_size != WEIGHT_BYTES:
        raise ValueError("checkpoint weight file is missing or has an unexpected size")
    weight_sha256 = sha256_file(path)
    if weight_sha256 != WEIGHT_SHA256:
        raise ValueError("checkpoint SHA-256 does not match pinned Hub LFS metadata")
    return weight_sha256


def audit(cache_dir: Path, output_path: Path) -> dict[str, Any]:
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoFeatureExtractor, AutoModel

    snapshot = Path(
        snapshot_download(
            repo_id=REPO_ID,
            revision=REVISION,
            cache_dir=cache_dir,
            allow_patterns=["README.md", "config.json", "preprocessor_config.json", WEIGHT_FILE],
        )
    )
    weights = snapshot / WEIGHT_FILE
    weight_sha256 = verify_weight_file(weights)

    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    feature_extractor = AutoFeatureExtractor.from_pretrained(
        snapshot, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        snapshot, local_files_only=True, use_safetensors=True
    ).to("cpu").eval()
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    sample_rate = int(feature_extractor.sampling_rate)
    if sample_rate != 16_000:
        raise ValueError(f"unexpected feature-extractor sample rate: {sample_rate}")
    waveform = np.zeros(sample_rate, dtype=np.float32)
    inputs = feature_extractor(waveform, sampling_rate=sample_rate, return_tensors="pt")
    if any(value.device.type != "cpu" for value in inputs.values()):
        raise ValueError("CPU audit unexpectedly created non-CPU model inputs")

    torch.set_grad_enabled(False)
    started = time.perf_counter()
    result = model(**inputs)
    forward_seconds = time.perf_counter() - started
    hidden = result.last_hidden_state
    if hidden.ndim != 3 or not torch.isfinite(hidden).all().item():
        raise ValueError("DistilHuBERT forward output is not finite [batch,time,hidden]")
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable_parameters != 0:
        raise ValueError("frozen encoder has trainable parameters")

    report = {
        "candidate": REPO_ID,
        "revision": REVISION,
        "license": LICENSE,
        "pretraining_dataset": PRETRAINING_DATASET,
        "weights": {
            "file": WEIGHT_FILE,
            "bytes": weights.stat().st_size,
            "sha256": weight_sha256,
            "snapshot_path": str(snapshot),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "safetensors": __import__("safetensors").__version__,
            "device": "cpu",
            "forward_seconds": forward_seconds,
            "sample_rate_hz": sample_rate,
            "sample_duration_seconds": 1,
            "output_shape": list(hidden.shape),
            "finite_output": True,
        },
        "architecture": {
            "model_type": config.get("model_type"),
            "hidden_size": config.get("hidden_size"),
            "hidden_layers": config.get("num_hidden_layers"),
            "parameters": total_parameters,
            "trainable_parameters_after_freeze": trainable_parameters,
        },
        "paired_av_encoder_budget": {
            "videoprism_b_parameters_from_prior_pinned_audit": VIDEOPRISM_B_PARAMETERS,
            "audio_plus_video_encoder_parameters": total_parameters + VIDEOPRISM_B_PARAMETERS,
            "includes_fusion_or_decision_head": False,
        },
        "gpu_used": False,
        "training_performed": False,
        "data_used": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.cache_dir, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
