"""Train-only descriptive rendering-cue screen on exact-factor-matched pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.audit_physionpp_train_data_quality import (
    _RECORD_FACTOR,
    _relative_media_path,
    _scenario_and_target_object,
)

TRAIN_SHA256 = "0de1bbbb1cc54000936c1771ea54e375c214fedda36734536f31a44c4f64932b"
PAIR_SHA256 = "a22fa791b05559dea1e2dcdd91dac687db07e48b9965b6a8fc82d955feb17293"
SAMPLED_FRAMES = 32
FEATURE_NAMES = (
    "mean_luminance",
    "luminance_spatial_std",
    "mean_saturation",
    "near_black_fraction",
    "near_white_fraction",
    "mean_spatial_gradient",
    "mean_temporal_abs_delta",
    "temporal_changed_pixel_fraction",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _clip_features(frames: list[np.ndarray]) -> dict[str, float]:
    if len(frames) != SAMPLED_FRAMES:
        raise ValueError(f"expected {SAMPLED_FRAMES} frames, got {len(frames)}")
    rgb = np.stack([np.asarray(frame, dtype=np.float32) / 255.0 for frame in frames])
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or not np.isfinite(rgb).all():
        raise ValueError("frames must be finite RGB images")
    luma = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    saturation = rgb.max(axis=-1) - rgb.min(axis=-1)
    grad_x = np.abs(luma[:, :, 1:] - luma[:, :, :-1]).mean()
    grad_y = np.abs(luma[:, 1:, :] - luma[:, :-1, :]).mean()
    temporal_delta = np.abs(luma[1:] - luma[:-1])
    return {
        "mean_luminance": float(luma.mean()),
        "luminance_spatial_std": float(luma.std(axis=(1, 2)).mean()),
        "mean_saturation": float(saturation.mean()),
        "near_black_fraction": float((rgb <= 2 / 255).all(axis=-1).mean()),
        "near_white_fraction": float((rgb >= 253 / 255).all(axis=-1).mean()),
        "mean_spatial_gradient": float((grad_x + grad_y) / 2),
        "mean_temporal_abs_delta": float(temporal_delta.mean()),
        "temporal_changed_pixel_fraction": float((temporal_delta > 10 / 255).mean()),
    }


def _decode_uniform(path: Path, expected_frames: int) -> list[np.ndarray]:
    import av

    indices = {
        round(i * (expected_frames - 1) / (SAMPLED_FRAMES - 1)) for i in range(SAMPLED_FRAMES)
    }
    chosen: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            raise ValueError(f"no video stream: {path}")
        decoded = 0
        for frame in container.decode(stream):
            if decoded in indices:
                chosen.append(frame.to_ndarray(format="rgb24"))
            decoded += 1
    if decoded != expected_frames:
        raise ValueError(f"decoded frame count {decoded} != manifest {expected_frames}: {path}")
    if len(chosen) != SAMPLED_FRAMES:
        raise ValueError(f"uniform sampler yielded {len(chosen)} frames: {path}")
    return chosen


def audit_pairs(
    train_rows: list[dict[str, Any]], pairs: list[dict[str, Any]], corpus_root: Path
) -> dict[str, Any]:
    rows = {row["id"]: row for row in train_rows}
    if len(rows) != len(train_rows) or any(row.get("split") != "train" for row in train_rows):
        raise ValueError("input must contain unique train-only records")
    if not pairs:
        raise ValueError("matched-pair manifest is empty")
    pair_ids: set[str] = set()
    receipts: list[dict[str, Any]] = []
    for pair in pairs:
        pair_id = pair.get("pair_id")
        if not isinstance(pair_id, str) or pair_id in pair_ids:
            raise ValueError("pair IDs must be unique strings")
        pair_ids.add(pair_id)
        negative = rows.get(pair.get("no_sample_id"))
        positive = rows.get(pair.get("yes_sample_id"))
        if negative is None or positive is None:
            raise ValueError(f"matched pair references non-train or missing row: {pair_id}")
        if negative.get("target") != "No" or positive.get("target") != "Yes":
            raise ValueError(f"pair labels do not match declared sides: {pair_id}")
        if negative["source_asset_group_id"] == positive["source_asset_group_id"]:
            raise ValueError(f"matched pair reuses source asset group: {pair_id}")
        negative_scenario, _ = _scenario_and_target_object(negative["source_record_id"])
        positive_scenario, _ = _scenario_and_target_object(positive["source_record_id"])
        negative_factors = tuple(sorted(_RECORD_FACTOR.findall(negative["source_record_id"])))
        positive_factors = tuple(sorted(_RECORD_FACTOR.findall(positive["source_record_id"])))
        expected_factors = tuple(sorted(tuple(factor) for factor in pair.get("factors", [])))
        if negative_scenario != pair["scenario"] or positive_scenario != pair["scenario"]:
            raise ValueError(f"pair scenario mismatch: {pair_id}")
        if negative_factors != positive_factors or negative_factors != expected_factors:
            raise ValueError(f"pair source factors do not match: {pair_id}")

        side_features: dict[str, dict[str, float]] = {}
        for side, row in (("no", negative), ("yes", positive)):
            media = row["media"][0]
            relative = _relative_media_path(media["path"])
            path = corpus_root.joinpath(*relative.parts).resolve(strict=True)
            if not path.is_relative_to(corpus_root.resolve(strict=True)):
                raise ValueError(f"media path escapes corpus root: {path}")
            if sha256_file(path) != media["sha256"]:
                raise ValueError(f"media SHA-256 mismatch: {row['id']}")
            side_features[side] = _clip_features(_decode_uniform(path, media["num_frames"]))
        delta = {
            name: side_features["yes"][name] - side_features["no"][name] for name in FEATURE_NAMES
        }
        receipts.append(
            {"pair_id": pair_id, "scenario": pair["scenario"], "delta_yes_minus_no": delta}
        )

    deltas = {
        name: np.asarray([r["delta_yes_minus_no"][name] for r in receipts])
        for name in FEATURE_NAMES
    }
    summary = {}
    for name, values in deltas.items():
        summary[name] = {
            "mean_yes_minus_no": float(values.mean()),
            "median_yes_minus_no": float(np.median(values)),
            "fraction_pairs_yes_greater": float((values > 0).mean()),
            "fraction_pairs_abs_difference_gt_0_01": float((np.abs(values) > 0.01).mean()),
        }
    by_scenario: dict[str, dict[str, Any]] = {}
    for scenario in sorted({r["scenario"] for r in receipts}):
        selected = [r for r in receipts if r["scenario"] == scenario]
        by_scenario[scenario] = {
            "pair_count": len(selected),
            "features": {
                name: {
                    "mean_yes_minus_no": float(
                        np.mean([r["delta_yes_minus_no"][name] for r in selected])
                    ),
                    "fraction_pairs_yes_greater": float(
                        np.mean([r["delta_yes_minus_no"][name] > 0 for r in selected])
                    ),
                }
                for name in FEATURE_NAMES
            },
        }
    return {
        "status": "PASS_TRAIN_ONLY_DESCRIPTIVE_SCREEN",
        "train_rows": len(train_rows),
        "matched_pairs": len(receipts),
        "unique_scenarios": len(by_scenario),
        "sampled_frames_per_clip": SAMPLED_FRAMES,
        "feature_summary": summary,
        "scenario_summary": by_scenario,
        "pair_receipts": receipts,
        "inference": "descriptive_only_no_p_values_or_blind_quality_claims",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-noncanonical-hashes", action="store_true")
    args = parser.parse_args()
    train_hash = sha256_file(args.train_manifest)
    pair_hash = sha256_file(args.pair_manifest)
    if not args.allow_noncanonical_hashes and (
        train_hash != TRAIN_SHA256 or pair_hash != PAIR_SHA256
    ):
        raise ValueError("input hashes differ from the frozen Physion++ train/pair artifacts")
    train_rows = [json.loads(line) for line in args.train_manifest.read_text().splitlines()]
    pairs = [json.loads(line) for line in args.pair_manifest.read_text().splitlines()]
    result = audit_pairs(train_rows, pairs, args.corpus_root)
    result["input_sha256"] = {"train_manifest": train_hash, "pair_manifest": pair_hash}
    result["script_sha256"] = sha256_file(Path(__file__).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "audit-report.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "pair_receipts"}, indent=2) + "\n"
    )
    with (args.output / "pair-deltas.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for receipt in result["pair_receipts"]:
            stream.write(json.dumps(receipt, sort_keys=True) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"pair_receipts", "scenario_summary"}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
