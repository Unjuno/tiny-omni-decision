"""Analyze first-order loss projections from a saved TRAIN-only gradient audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_projection_ratios(
    stage_norm: float,
    auxiliary_norm: float,
    cosine: float,
    auxiliary_weight: float,
) -> tuple[float, float]:
    """Return normalized dot products of each loss gradient with g + λa."""
    values = (stage_norm, auxiliary_norm, cosine, auxiliary_weight)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("gradient projection inputs must be finite")
    if stage_norm <= 0 or auxiliary_norm <= 0 or auxiliary_weight < 0:
        raise ValueError("gradient norms must be positive and auxiliary weight nonnegative")
    primary = 1.0 + auxiliary_weight * cosine * auxiliary_norm / stage_norm
    auxiliary = auxiliary_weight + cosine * stage_norm / auxiliary_norm
    return primary, auxiliary


def summarize_groups(rows: list[dict[str, Any]], weight: float) -> dict[str, Any]:
    if not rows:
        raise ValueError("gradient audit must contain at least one group")
    primary_ratios: list[float] = []
    auxiliary_ratios: list[float] = []
    for row in rows:
        primary, auxiliary = group_projection_ratios(
            float(row["stage_gradient_l2"]),
            float(row["auxiliary_gradient_l2"]),
            float(row["cosine"]),
            weight,
        )
        primary_ratios.append(primary)
        auxiliary_ratios.append(auxiliary)
    return {
        "groups": len(rows),
        "nonpositive_primary_projection_groups": sum(value <= 0 for value in primary_ratios),
        "nonpositive_auxiliary_projection_groups": sum(value <= 0 for value in auxiliary_ratios),
        "minimum_primary_projection_ratio": min(primary_ratios),
        "minimum_auxiliary_projection_ratio": min(auxiliary_ratios),
        "mean_primary_projection_ratio": sum(primary_ratios) / len(primary_ratios),
        "mean_auxiliary_projection_ratio": sum(auxiliary_ratios) / len(auxiliary_ratios),
    }


def analyze(input_path: Path, config_path: Path, expected_input_sha256: str) -> dict[str, Any]:
    actual_sha256 = sha256_file(input_path)
    if actual_sha256.lower() != expected_input_sha256.lower():
        raise ValueError(
            f"input hash mismatch: expected {expected_input_sha256}, got {actual_sha256}"
        )
    audit = json.loads(input_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    weight = float(config["training"]["auxiliary_loss_weight"])
    measurements = audit["measurements"]
    summaries = {
        name: summarize_groups(value["groups"], weight)
        for name, value in measurements.items()
    }
    pooled_ratios = {}
    for name, value in measurements.items():
        pooled = value["group_weighted_cosine"]
        pooled_ratios[name] = {
            "auxiliary_over_primary_gradient_norm": (
                float(pooled["auxiliary_gradient_l2"]) / float(pooled["stage_gradient_l2"])
            )
        }
    return {
        "schema_version": 1,
        "status": "PASS_TRAIN_ONLY_FIRST_ORDER_PROJECTION_DIAGNOSTIC",
        "source_gradient_audit_sha256": actual_sha256,
        "config_sha256": sha256_file(config_path),
        "source_commit": audit["source_commit"],
        "selected_checkpoint_sha256": audit["selected_checkpoint_sha256"],
        "task": "future_subtask primary CE + future_gripper_state_transition auxiliary CE",
        "scope": {
            "split": "TRAIN only",
            "groups": audit["train_groups"],
            "examples": audit["train_examples"],
            "optimizer_updates": 0,
            "validation_data_loaded": False,
            "sealed_audit_loaded": False,
            "model_or_media_loaded": False,
            "gpu_used": False,
        },
        "auxiliary_loss_weight": weight,
        "definition": {
            "combined_descent_direction": "-(g_primary + lambda * g_auxiliary)",
            "primary_projection_ratio": "1 + lambda * cosine * ||g_auxiliary|| / ||g_primary||",
            "auxiliary_projection_ratio": "lambda + cosine * ||g_primary|| / ||g_auxiliary||",
            "interpretation": (
                "A positive ratio means the combined Euclidean descent direction "
                "decreases that group's corresponding loss to first order."
            ),
        },
        "per_group": summaries,
        "pooled_gradient_norm_ratios": pooled_ratios,
        "limitations": [
            "Per-group directions are not one shared direction aggregated across all groups.",
            "This is a local Euclidean first-order calculation, not an AdamW update "
            "or held-out quality result.",
            "The selected checkpoint was chosen on an exposed 15-group validation split.",
            "The source is one simulated kitchen task family with an imbalanced auxiliary target.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--expected-input-sha256", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    input_path = args.input.resolve(strict=True)
    config_path = args.config.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite analysis output: {output}")
    result = analyze(input_path, config_path, args.expected_input_sha256)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
