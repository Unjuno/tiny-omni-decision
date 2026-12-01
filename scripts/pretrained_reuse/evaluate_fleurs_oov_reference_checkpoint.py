"""Inference-only comparison of a pinned Path A checkpoint on frozen FLEURS OOV dev.

This script consumes only an already frozen manifest and feature caches. It
does not load audio, fit weights, select a checkpoint, or inspect official test
or sealed-audit data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.pretrained_reuse.fit_fleurs_transcript_patha import (
    _aggregate_groups,
    _build_rows,
    _predict,
    _serialize_predictions,
)
from tiny_omni_decision.audio_runtime import PAIR_FEATURE_SIZE, READOUT_HIDDEN_SIZE
from tiny_omni_decision.dataset import sha256_file
from tiny_omni_decision.decision import FrozenFeatureCandidateScorer


def score_checkpoint(
    checkpoint: Path,
    rows: dict[str, dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Load a readout strictly and score already assembled frozen features."""
    model = FrozenFeatureCandidateScorer(PAIR_FEATURE_SIZE, READOUT_HIDDEN_SIZE).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    logits = _predict(model, rows, device)
    return logits, _aggregate_groups(rows, logits)


def _feature_map(path: Path, ids_key: str, values_key: str, split: str):
    with np.load(path, allow_pickle=False) as archive:
        ids = archive[f"{split}_{ids_key}"].astype(str)
        values = archive[f"{split}_{values_key}"]
    if len(ids) != len(values) or len(set(ids.tolist())) != len(ids):
        raise ValueError(f"invalid {split} feature cache IDs")
    return dict(zip(ids.tolist(), values, strict=True))


def _text_feature_map(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        texts = archive["texts"].astype(str)
        values = archive["features"]
    if len(texts) != len(values) or len(set(texts.tolist())) != len(texts):
        raise ValueError("invalid text feature cache IDs")
    return dict(zip(texts.tolist(), values, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-features", type=Path, required=True)
    parser.add_argument("--text-features", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--expected-audio-features-sha256", required=True)
    parser.add_argument("--expected-text-features-sha256", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    for label, path, expected in (
        ("manifest", args.manifest, args.expected_manifest_sha256),
        ("audio features", args.audio_features, args.expected_audio_features_sha256),
        ("text features", args.text_features, args.expected_text_features_sha256),
        ("checkpoint", args.checkpoint, args.expected_checkpoint_sha256),
    ):
        actual = sha256_file(path.resolve(strict=True))
        if actual.lower() != expected.lower():
            raise ValueError(f"{label} SHA-256 mismatch: {actual}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    conditions = manifest.get("conditions")
    if not isinstance(conditions, list) or len(conditions) != 2 or conditions[0] != "random":
        raise ValueError("unexpected frozen task conditions")
    import scripts.pretrained_reuse.fit_fleurs_transcript_patha as fitter

    fitter.CONDITIONS = tuple(conditions)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    audio = _feature_map(args.audio_features, "ids", "features", "dev")
    text = _text_feature_map(args.text_features)
    rows = _build_rows(manifest["examples"]["dev"], audio, text, audio_enabled=True)
    logits, groups = score_checkpoint(args.checkpoint, rows, device)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    predictions = output / "predictions.jsonl"
    _serialize_predictions(
        predictions,
        manifest["examples"]["dev"],
        rows,
        logits,
        "old_patha_joint_reference",
    )
    report = {
        "status": "inference_only_complete",
        "scope": (
            "old Path A checkpoint on OOV-derived dev; no fitting or checkpoint selection"
        ),
        "condition_metrics": {key: value["metrics"] for key, value in groups.items()},
        "group_count": {key: len(value["group_ids"]) for key, value in groups.items()},
        "input_sha256": {
            "manifest": sha256_file(args.manifest),
            "audio_features": sha256_file(args.audio_features),
            "text_features": sha256_file(args.text_features),
            "checkpoint": sha256_file(args.checkpoint),
        },
        "predictions_sha256": sha256_file(predictions),
        "device": args.device,
        "sealed_audit_accessed": False,
        "official_test_accessed": False,
    }
    (output / "evaluation-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
