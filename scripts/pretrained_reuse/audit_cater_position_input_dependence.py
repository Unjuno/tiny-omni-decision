"""Audit whether the fitted CATER position head uses video-specific input."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

FEATURE_METADATA_SHA256 = "0557350b773cf62d24a224cfc485e0cdea0318075410c718adc7af4d66351ffa"
POSITION_METADATA_SHA256 = "6e64329f60ee36af707f2ad772c3d80820690575845f11265df064a9b180211c"
BEST_CHECKPOINT_SHA256 = "723d6762813682828304a47388676d25152cd821fdb26fc3712ea48507b59ca8"
POSITION_BEST_RELATIVE = (
    Path("cater-count-position-aux-dinov2-small-20261209-attempt-01") / "position-aux-best.pt"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _conditional_donor_indices(
    visibility: np.ndarray, *, seed: int
) -> tuple[np.ndarray, dict[str, int]]:
    """Create a derangement within identical visible-slot patterns."""
    if visibility.ndim != 2 or visibility.dtype != np.bool_:
        raise ValueError("visibility must be a two-dimensional bool array")
    groups: dict[bytes, list[int]] = defaultdict(list)
    for index, row in enumerate(visibility):
        groups[np.packbits(row, bitorder="little").tobytes()].append(index)
    donors = np.full(len(visibility), -1, dtype=np.int64)
    eligible_examples = 0
    eligible_groups = 0
    rng = np.random.default_rng(seed)
    for members in groups.values():
        if len(members) < 2:
            continue
        order = rng.permutation(np.asarray(members, dtype=np.int64))
        offset = int(rng.integers(1, len(order)))
        donors[order] = np.roll(order, offset)
        eligible_examples += len(order)
        eligible_groups += 1
    return donors, {
        "visibility_patterns": len(groups),
        "eligible_patterns": eligible_groups,
        "eligible_examples": eligible_examples,
        "excluded_singleton_examples": int(len(visibility) - eligible_examples),
    }


def _video_and_axis_mae(
    prediction: np.ndarray, target: np.ndarray, visibility: np.ndarray
) -> dict[str, Any]:
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("prediction and target must have matching [N, slots, xyz] shapes")
    if visibility.shape != prediction.shape[:2]:
        raise ValueError("visibility does not align with coordinate arrays")
    if not visibility.any(axis=1).all():
        raise ValueError("every scored video must contain at least one visible slot")
    absolute = np.abs(prediction - target)
    per_video = np.asarray(
        [absolute[i, visibility[i]].mean() for i in range(len(visibility))],
        dtype=np.float64,
    )
    selected = np.broadcast_to(visibility[..., None], absolute.shape)
    return {
        "videos": int(len(visibility)),
        "visible_slots": int(visibility.sum()),
        "video_macro_xyz_mae": float(per_video.mean()),
        "video_macro_xyz_mae_median": float(np.median(per_video)),
        "coordinate_micro_xyz_mae": float(absolute[selected].mean()),
        "coordinate_micro_xyz_mae_by_axis": [
            float(absolute[..., axis][visibility].mean()) for axis in range(3)
        ],
        "per_video_xyz_mae": per_video,
    }


def _bootstrap_difference(
    donor: np.ndarray,
    matched: np.ndarray,
    *,
    seed: int,
    replicates: int = 2000,
) -> dict[str, Any]:
    if donor.shape != matched.shape or donor.ndim != 1 or not len(donor):
        raise ValueError("paired per-video errors must be non-empty and have matching shape")
    delta = donor - matched
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        rows = rng.integers(0, len(delta), size=len(delta))
        draws[index] = delta[rows].mean()
    return {
        "unit": "video",
        "replicates": replicates,
        "seed": seed,
        "donor_minus_matched_video_macro_xyz_mae": float(delta.mean()),
        "ci95_percentile": [float(value) for value in np.quantile(draws, [0.025, 0.975])],
    }


def _load_train_inputs(
    feature_dir: Path, target_dir: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, str]]:
    feature_metadata_path = feature_dir / "run-metadata.json"
    target_metadata_path = target_dir / "position-target-metadata.json"
    if _sha256(feature_metadata_path) != FEATURE_METADATA_SHA256:
        raise ValueError("frozen feature metadata hash differs from the recorded input")
    if _sha256(target_metadata_path) != POSITION_METADATA_SHA256:
        raise ValueError("position target metadata hash differs from the recorded input")
    feature_meta = json.loads(feature_metadata_path.read_text(encoding="utf-8"))
    target_meta = json.loads(target_metadata_path.read_text(encoding="utf-8"))
    if feature_meta.get("sealed_audit_loaded") is not False:
        raise ValueError("feature cache does not attest sealed-audit isolation")
    if target_meta.get("status") != "PASS_TARGET_CACHE_ALIGNED_TO_FROZEN_FEATURE_IDS":
        raise ValueError("position targets have not passed the alignment gate")
    expected_feature_metadata = target_meta["reference_feature_cache"]["metadata_sha256"]
    if expected_feature_metadata != FEATURE_METADATA_SHA256:
        raise ValueError("position target cache references different feature metadata")

    names = {
        "features": "train-features.npy",
        "labels": "train-labels.npy",
        "ids": "train-video-ids.txt",
        "positions": "train-frame24-xyz.npy",
        "visibility": "train-frame24-visible.npy",
    }
    paths = {
        "features": feature_dir / names["features"],
        "labels": feature_dir / names["labels"],
        "ids": feature_dir / names["ids"],
        "positions": target_dir / names["positions"],
        "visibility": target_dir / names["visibility"],
    }
    target_ids_path = target_dir / "train-video-ids.txt"
    hashes = {key: _sha256(path) for key, path in paths.items()}
    target_ids_bytes = target_ids_path.read_bytes()
    if target_ids_bytes != paths["ids"].read_bytes():
        raise ValueError("TRAIN feature and position target ID files differ byte-for-byte")
    hashes["target_ids"] = hashlib.sha256(target_ids_bytes).hexdigest()
    expected = {
        "features": "622a00c8b5bda7655541c5af54d587de3fcfedfc1cc000368ef200bfd84aa1f1",
        "labels": "58fd336e7fec0560532b45038d2dcae21d13ffa32c3e4e971b02603d3e4e7f8e",
        "ids": "ed586519274c48ab7bf8f3224ea356bc73720798143bf06c727163c20b797ce1",
        "positions": "ac7b69493dc36dd542952038f70845392d619bdffeba7e2c61dbb41938732b93",
        "visibility": "f600773cb384c8b70fe6b2a9d8ef4b135bd5f888f25548956ed57a1f27e63172",
    }
    for key, expected_hash in expected.items():
        if hashes[key] != expected_hash:
            raise ValueError(f"{key} hash differs from the recorded TRAIN artifact")

    features = np.load(paths["features"], mmap_mode="r", allow_pickle=False)
    labels = np.load(paths["labels"], mmap_mode="r", allow_pickle=False)
    positions = np.load(paths["positions"], mmap_mode="r", allow_pickle=False)
    visibility = np.load(paths["visibility"], mmap_mode="r", allow_pickle=False)
    ids_bytes = paths["ids"].read_bytes()
    ids = ids_bytes.decode("ascii").splitlines()
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate TRAIN video IDs")
    if features.shape != (len(ids), 8, 384) or labels.shape != (len(ids),):
        raise ValueError("unexpected TRAIN frozen feature or count-label shape")
    if positions.shape != (len(ids), 10, 3) or visibility.shape != (len(ids), 10):
        raise ValueError("unexpected TRAIN position-target shape")
    if not np.array_equal(visibility.sum(axis=1), labels):
        raise ValueError("TRAIN mask visibility does not reproduce the count label")
    if not np.isfinite(features).all() or not np.isfinite(positions).all():
        raise ValueError("TRAIN features or sanitized coordinates are non-finite")
    if not visibility.any(axis=1).all() or not np.isfinite(positions[visibility]).all():
        raise ValueError("TRAIN visible coordinate targets are empty or non-finite")
    return features, labels, positions, visibility, ids, hashes


def run_audit(
    feature_dir: Path,
    target_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    *,
    batch_size: int = 1024,
    bootstrap_replicates: int = 2000,
) -> dict[str, Any]:
    import torch
    from torch.nn import functional as F

    from scripts.pretrained_reuse.train_cater_position_auxiliary import (
        PositionAuxiliaryReadout,
    )

    if output_dir.exists():
        raise FileExistsError(
            "output directory must be new; existing artifacts are never overwritten"
        )
    if _sha256(checkpoint) != BEST_CHECKPOINT_SHA256:
        raise ValueError("best checkpoint hash differs from the selected artifact manifest")
    started = datetime.now(UTC).isoformat()
    wall_started = time.perf_counter()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    features, labels, positions, visibility, ids, input_hashes = _load_train_inputs(
        feature_dir, target_dir
    )
    donors, donor_accounting = _conditional_donor_indices(visibility, seed=17017)
    eligible = donors >= 0
    if not eligible.any():
        raise ValueError("no videos share a visible-slot pattern for matched donor control")

    position_tensor = torch.from_numpy(np.array(positions, copy=True)).float()
    visibility_tensor = torch.from_numpy(np.array(visibility, copy=True))
    position_mean = position_tensor[visibility_tensor].mean(dim=0)
    position_std = position_tensor[visibility_tensor].std(dim=0, unbiased=False).clamp_min(1e-6)
    model = PositionAuxiliaryReadout().cpu().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    predictions = np.empty((len(ids), 10, 3), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            end = min(len(ids), start + batch_size)
            batch = torch.from_numpy(np.array(features[start:end, :7], dtype=np.float32, copy=True))
            batch = F.normalize(batch, dim=-1)
            _, normalized_xyz = model(batch)
            predictions[start:end] = (normalized_xyz * position_std + position_mean).cpu().numpy()

    eligible_rows = np.flatnonzero(eligible)
    eligible_visibility = np.asarray(visibility[eligible_rows], dtype=np.bool_)
    target = np.asarray(positions[eligible_rows], dtype=np.float32)
    matched = predictions[eligible_rows]
    donor_predictions = predictions[donors[eligible_rows]]
    matched_stats = _video_and_axis_mae(matched, target, eligible_visibility)
    donor_stats = _video_and_axis_mae(donor_predictions, target, eligible_visibility)

    slot_means = np.zeros((10, 3), dtype=np.float64)
    slot_counts = np.asarray(visibility, dtype=np.int64).sum(axis=0)
    for slot in range(10):
        if slot_counts[slot] > 0:
            slot_means[slot] = np.asarray(positions[visibility[:, slot], slot]).mean(axis=0)
    mean_prediction = np.broadcast_to(slot_means, target.shape).copy()
    for local_index in range(len(eligible_rows)):
        visible_slots = eligible_visibility[local_index]
        mean_prediction[local_index, visible_slots] = (
            slot_means[visible_slots] * slot_counts[visible_slots, None]
            - target[local_index, visible_slots]
        ) / (slot_counts[visible_slots, None] - 1).clip(min=1)
    mean_stats = _video_and_axis_mae(mean_prediction, target, eligible_visibility)

    bootstrap = _bootstrap_difference(
        donor_stats["per_video_xyz_mae"],
        matched_stats["per_video_xyz_mae"],
        seed=17018,
        replicates=bootstrap_replicates,
    )
    mean_bootstrap = _bootstrap_difference(
        mean_stats["per_video_xyz_mae"],
        matched_stats["per_video_xyz_mae"],
        seed=17019,
        replicates=bootstrap_replicates,
    )
    counts = np.asarray(labels, dtype=np.int64)
    artifact = {
        "schema_version": 1,
        "id": "cater-position-input-dependence-20261209",
        "status": "COMPLETED_TRAIN_ONLY_INPUT_DEPENDENCE_DIAGNOSTIC",
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(),
        "device": "cpu",
        "source_revision": (
            "google-deepmind/multi_object_datasets@a32c3bcbb4c75cb7243894d45fb6f226cd906f65"
        ),
        "encoder_revision": "facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056",
        "checkpoint_sha256": _sha256(checkpoint),
        "input_hashes": input_hashes,
        "scope": {
            "split": "existing TRAIN feature/target cache only",
            "examples": len(ids),
            "unique_video_ids": len(set(ids)),
            "count_support": {
                str(value): int((counts == value).sum()) for value in np.unique(counts)
            },
            "official_validation_arrays_loaded": False,
            "sealed_audit_loaded": False,
            "training_performed": False,
            "features_used": (
                "first seven frozen DINOv2 CLS vectors for frames 17-23; frame 24 excluded"
            ),
            "donor_control": (
                "predictions deranged among TRAIN videos with identical "
                "frame-24 visibility masks; slot visibilities and count fixed"
            ),
            "baseline": "leave-one-video-out per-slot TRAIN coordinate mean",
            "interpretation_limit": (
                "checkpoint was trained on these same TRAIN videos; diagnostic "
                "tests input-specific fit signal only, not generalization, "
                "target validity, or decision quality"
            ),
        },
        "donor_accounting": donor_accounting,
        "paired_errors": {
            "matched_model": {
                key: value for key, value in matched_stats.items() if key != "per_video_xyz_mae"
            },
            "same_visibility_donor_model_prediction": {
                key: value for key, value in donor_stats.items() if key != "per_video_xyz_mae"
            },
            "leave_one_video_out_slot_mean": {
                key: value for key, value in mean_stats.items() if key != "per_video_xyz_mae"
            },
            "video_identity_bootstrap": bootstrap,
            "slot_mean_identity_bootstrap": mean_bootstrap,
        },
        "wall_seconds": time.perf_counter() - wall_started,
        "output_predictions": "predictions.npz",
    }
    output_dir.mkdir(parents=True)
    np.savez_compressed(
        output_dir / "predictions.npz",
        train_video_ids=np.asarray(ids, dtype="U64"),
        count_labels=np.asarray(labels),
        visibility=np.asarray(visibility),
        target_xyz=np.asarray(positions),
        matched_prediction_xyz=predictions,
        donor_source_indices=donors,
    )
    output_path = output_dir / "result.json"
    output_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    (output_dir / "artifact-hashes.json").write_text(
        json.dumps(
            {name: _sha256(output_dir / name) for name in ("result.json", "predictions.npz")},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    result = run_audit(
        args.feature_dir,
        args.target_dir,
        args.checkpoint,
        args.output_dir,
        batch_size=args.batch_size,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
