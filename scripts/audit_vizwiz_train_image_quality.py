"""Describe low-level image quality in the frozen VizWiz train split only."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from scripts.audit_vizwiz_train_annotations import _source_groups, normalize_text

EXPECTED_TRAIN_SHA256 = "7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738"
EXPECTED_SPLIT_SHA256 = "86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f"
EXPECTED_IDENTITY_SHA256 = "feda6851aae8fd061803ec1f32476d3a5c58bb9cc96b6e2a295061208b993dba"
EXPECTED_ANNOTATION_SHA256 = "f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351"
EXPECTED_ARCHIVE_SHA256 = "f31d712fe0bd6b136b100b7d5677b0006dcda64704f0b5f7af2f5f1373215d74"
EXPECTED_ARCHIVE_BYTES = 11_298_421_598
EXPECTED_ARCHIVE_ETAG = '"2a1703b5e-59afdc1e58080"'
FEATURE_SIZE = 96
BOOTSTRAP_SEED = 17
BOOTSTRAP_REPEATS = 1_000
FEATURE_NAMES = (
    "width",
    "height",
    "aspect_ratio",
    "encoded_bytes",
    "gray_mean_96px",
    "gray_std_96px",
    "near_black_fraction_96px",
    "near_white_fraction_96px",
    "mean_abs_gradient_96px",
    "laplacian_variance_96px",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.name.casefold() != "train.jsonl":
        raise ValueError("input must be the frozen train.jsonl file")
    rows = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid train JSONL at line {line_number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"train JSONL line {line_number} is not an object")
            rows.append(row)
    if not rows:
        raise ValueError("frozen train split is empty")
    return rows


def image_quality_features(
    image_bytes: bytes, encoded_bytes: int | None = None
) -> dict[str, float]:
    """Compute fixed-resolution descriptive proxies; no source pixels are returned."""
    with Image.open(io.BytesIO(image_bytes)) as source:
        if source.format != "JPEG":
            raise ValueError("train image must be JPEG")
        image = ImageOps.exif_transpose(source).convert("L")
        width, height = image.size
        image.thumbnail((FEATURE_SIZE, FEATURE_SIZE), Image.Resampling.LANCZOS)
        gray = np.asarray(image, dtype=np.float32)
    if gray.ndim != 2 or gray.size == 0 or not np.isfinite(gray).all():
        raise ValueError("image conversion produced invalid grayscale pixels")
    dx = np.diff(gray, axis=1)
    dy = np.diff(gray, axis=0)
    if min(gray.shape) >= 3:
        laplacian = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        laplacian_variance = float(np.var(laplacian))
    else:
        laplacian_variance = 0.0
    result = {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": float(width / height),
        "encoded_bytes": float(encoded_bytes if encoded_bytes is not None else len(image_bytes)),
        "gray_mean_96px": float(np.mean(gray)),
        "gray_std_96px": float(np.std(gray)),
        "near_black_fraction_96px": float(np.mean(gray <= 8.0)),
        "near_white_fraction_96px": float(np.mean(gray >= 247.0)),
        "mean_abs_gradient_96px": float((np.abs(dx).mean() + np.abs(dy).mean()) / 2.0),
        "laplacian_variance_96px": laplacian_variance,
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("image quality features contain non-finite values")
    return result


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"q10": None, "q25": None, "median": None, "q75": None, "q90": None}
    q10, q25, median, q75, q90 = np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {
        "q10": float(q10),
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
        "q90": float(q90),
    }


def summarize_rows(
    rows: list[dict[str, Any]],
    media_features: dict[str, dict[str, float]],
    media_sha_by_id: dict[str, str],
    *,
    bootstrap_repeats: int = BOOTSTRAP_REPEATS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Aggregate image proxies and group-bootstrap label differences."""
    if not rows or not media_features:
        raise ValueError("train rows and media features must be non-empty")
    values_by_label: dict[str, dict[str, list[float]]] = {
        "0": {feature: [] for feature in FEATURE_NAMES},
        "1": {feature: [] for feature in FEATURE_NAMES},
    }
    rows_by_stratum: dict[str, list[dict[str, Any]]] = {}
    image_hash_to_features = media_features
    for row in rows:
        label = row.get("answerable")
        image_id = row.get("image")
        question = row.get("question")
        answers = row.get("answers")
        if type(label) is not int or label not in (0, 1):
            raise ValueError("train rows must have binary labels")
        if not isinstance(image_id, str) or image_id not in media_sha_by_id:
            raise ValueError("train image ID is missing from the media identity map")
        media_sha = media_sha_by_id[image_id]
        if media_sha not in image_hash_to_features:
            raise ValueError("train image features are missing for an exact media hash")
        if not isinstance(question, str) or not normalize_text(question):
            raise ValueError("train question is empty")
        if not isinstance(answers, list) or len(answers) != 10:
            raise ValueError("train row must have ten crowd answers")
        votes = 0
        for answer in answers:
            if not isinstance(answer, dict) or not isinstance(answer.get("answer"), str):
                raise ValueError("malformed train crowd answer")
            votes += normalize_text(answer["answer"]) == "unanswerable"
        if votes == 5:
            stratum = f"label_{label}_tie"
        elif (label == 0 and votes > 5) or (label == 1 and votes < 5):
            stratum = f"label_{label}_agree"
        else:
            stratum = f"label_{label}_conflict"
        rows_by_stratum.setdefault(stratum, []).append(row)
        for feature in FEATURE_NAMES:
            values_by_label[str(label)][feature].append(media_features[media_sha][feature])

    components = _source_groups(rows, media_sha_by_id)
    groups = list(components.values())
    rng = np.random.default_rng(bootstrap_seed)
    group_feature_sums = np.zeros((len(groups), 2, len(FEATURE_NAMES)), dtype=np.float64)
    group_row_counts = np.zeros((len(groups), 2), dtype=np.int64)
    feature_indices = {feature: index for index, feature in enumerate(FEATURE_NAMES)}
    for group_index, group_rows in enumerate(groups):
        for row in group_rows:
            label_index = row["answerable"]
            feature_set = media_features[media_sha_by_id[row["image"]]]
            for feature, feature_index in feature_indices.items():
                group_feature_sums[group_index, label_index, feature_index] += feature_set[feature]
            group_row_counts[group_index, label_index] += 1

    bootstrap_differences = np.empty((bootstrap_repeats, len(FEATURE_NAMES)), dtype=np.float64)
    for repeat_index in range(bootstrap_repeats):
        sampled_indices = rng.integers(0, len(groups), size=len(groups))
        sampled_sums = group_feature_sums[sampled_indices].sum(axis=0)
        sampled_counts = group_row_counts[sampled_indices].sum(axis=0)
        bootstrap_differences[repeat_index, :] = (
            sampled_sums[0] / sampled_counts[0] - sampled_sums[1] / sampled_counts[1]
        )

    class_summaries = {
        label: {
            "rows": len(values_by_label[label][FEATURE_NAMES[0]]),
            "features_row_weighted_mean": {
                feature: float(np.mean(values_by_label[label][feature]))
                for feature in FEATURE_NAMES
            },
            "features": {
                feature: _quantiles(values_by_label[label][feature]) for feature in FEATURE_NAMES
            },
        }
        for label in ("0", "1")
    }
    stratum_summaries = {}
    for stratum, stratum_rows in sorted(rows_by_stratum.items()):
        stratum_features = {feature: [] for feature in FEATURE_NAMES}
        for row in stratum_rows:
            feature_set = media_features[media_sha_by_id[row["image"]]]
            for feature in FEATURE_NAMES:
                stratum_features[feature].append(feature_set[feature])
        stratum_summaries[stratum] = {
            "rows": len(stratum_rows),
            "features": {
                feature: _quantiles(stratum_features[feature]) for feature in FEATURE_NAMES
            },
        }

    differences = {}
    for feature_index, feature in enumerate(FEATURE_NAMES):
        delta = class_summaries["0"]["features_row_weighted_mean"][feature] - class_summaries[
            "1"
        ]["features_row_weighted_mean"][feature]
        lower, upper = np.quantile(bootstrap_differences[:, feature_index], [0.025, 0.975])
        differences[feature] = {
            "label_0_minus_label_1_row_weighted_mean": float(delta),
            "connected_source_group_bootstrap_95pct_interval": [float(lower), float(upper)],
        }
    return {
        "schema_version": 1,
        "source": "frozen VizWiz publisher-train-derived train split only",
        "rows": len(rows),
        "unique_exact_media_assets": len(media_features),
        "connected_source_groups": len(groups),
        "publisher_validation_or_test_annotations_loaded": False,
        "sealed_audit_loaded": False,
        "feature_definition": {
            "resize": f"Pillow Lanczos thumbnail, max {FEATURE_SIZE}x{FEATURE_SIZE}, grayscale",
            "gray_thresholds": {"near_black_max": 8, "near_white_min": 247},
            "mean_abs_gradient": "mean absolute finite differences along x and y, averaged",
            "laplacian_variance": "variance of four-neighbor discrete Laplacian",
            "limitations": [
                "low-resolution appearance proxies, not human visual-observability judgments",
                "brightness and sharpness are confounded by scene content and camera processing",
                "no threshold was used to relabel or remove examples",
            ],
        },
        "bootstrap": {
            "cluster": "connected components of normalized question and exact image SHA-256",
            "seed": bootstrap_seed,
            "repeats": bootstrap_repeats,
            "interval": (
                "percentile 2.5/97.5 percentiles of label-0 minus label-1 row-weighted mean"
            ),
        },
        "by_answerability_label": class_summaries,
        "by_crowd_agreement_stratum": stratum_summaries,
        "label_0_minus_label_1_mean_differences": differences,
        "raw_questions_answers_image_ids_or_pixel_arrays_included": False,
    }


def audit_train_image_quality(
    train_jsonl: Path,
    split_manifest_path: Path,
    identity_manifest_path: Path,
    download_receipt_path: Path,
    image_archive_path: Path,
    *,
    bootstrap_repeats: int = BOOTSTRAP_REPEATS,
) -> dict[str, Any]:
    """Verify pins and extract aggregate features from unique train images."""
    train_sha = sha256_file(train_jsonl)
    split_sha = sha256_file(split_manifest_path)
    identity_sha = sha256_file(identity_manifest_path)
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    identity_manifest = json.loads(identity_manifest_path.read_text(encoding="utf-8"))
    receipt = json.loads(download_receipt_path.read_text(encoding="utf-8"))
    if train_sha != EXPECTED_TRAIN_SHA256:
        raise ValueError("train JSONL does not match the frozen train pin")
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise ValueError("split manifest does not match its pin")
    if identity_sha != EXPECTED_IDENTITY_SHA256:
        raise ValueError("identity manifest does not match its pin")
    if split_manifest.get("source_train_json_sha256") != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("split was not made from the pinned publisher train annotations")
    if split_manifest.get("publisher_validation_or_test_annotations_loaded") is not False:
        raise ValueError("split manifest does not certify validation/test isolation")
    if split_manifest.get("publisher_test_annotations_used") is not False:
        raise ValueError("publisher test annotations must remain unused")
    if split_manifest.get("files", {}).get("train.jsonl", {}).get("sha256") != train_sha:
        raise ValueError("train JSONL does not match frozen split manifest")
    if split_manifest.get("image_identity_manifest_sha256") != identity_sha:
        raise ValueError("identity manifest hash does not match frozen split")
    if identity_manifest.get("annotation_train_json_sha256") != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("identity map does not match the pinned annotations")
    if identity_manifest.get("archive_sha256") != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("identity map does not match the verified archive")
    if receipt.get("sha256") != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("download receipt does not match the verified archive")
    if (
        receipt.get("bytes") != EXPECTED_ARCHIVE_BYTES
        or receipt.get("etag") != EXPECTED_ARCHIVE_ETAG
    ):
        raise ValueError("archive size or ETag does not match the verified archive")
    if image_archive_path.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        raise ValueError("local archive size does not match the verified archive")

    rows = load_jsonl(train_jsonl)
    ordered_ids_sha = hashlib.sha256(
        "\n".join(row.get("image", "") for row in rows).encode()
    ).hexdigest()
    if ordered_ids_sha != split_manifest.get("splits", {}).get("train", {}).get(
        "ordered_image_ids_sha256"
    ):
        raise ValueError("train JSONL order does not match frozen split identity receipt")
    media_sha_by_id = identity_manifest.get("image_id_to_sha256")
    dimensions_by_id = identity_manifest.get("dimensions")
    if not isinstance(media_sha_by_id, dict) or not isinstance(dimensions_by_id, dict):
        raise ValueError("identity manifest is missing media hashes or dimensions")
    if not set(row["image"] for row in rows) <= set(media_sha_by_id):
        raise ValueError("identity map does not cover the frozen train rows")

    representative_id_by_sha: dict[str, str] = {}
    for row in rows:
        image_id = row["image"]
        representative_id_by_sha.setdefault(media_sha_by_id[image_id], image_id)
    media_features: dict[str, dict[str, float]] = {}
    with zipfile.ZipFile(image_archive_path) as archive:
        names = set(archive.namelist())
        for media_sha, image_id in representative_id_by_sha.items():
            member = f"train/{image_id}"
            if member not in names:
                raise ValueError("a train image referenced by the frozen split is absent from ZIP")
            info = archive.getinfo(member)
            image_bytes = archive.read(member)
            if hashlib.sha256(image_bytes).hexdigest() != media_sha:
                raise ValueError("train image bytes do not match exact-media identity map")
            features = image_quality_features(image_bytes, info.file_size)
            expected_dimensions = dimensions_by_id.get(image_id)
            if expected_dimensions != [int(features["width"]), int(features["height"])]:
                # Identity audit stores source pixel dimensions before EXIF transpose.
                with Image.open(io.BytesIO(image_bytes)) as original:
                    raw_size = [int(original.size[0]), int(original.size[1])]
                if expected_dimensions != raw_size:
                    raise ValueError("decoded dimensions differ from the pinned identity map")
                features["width"], features["height"] = map(float, raw_size)
                features["aspect_ratio"] = raw_size[0] / raw_size[1]
            media_features[media_sha] = features

    result = summarize_rows(
        rows,
        media_features,
        media_sha_by_id,
        bootstrap_repeats=bootstrap_repeats,
    )
    result.update(
        {
            "train_jsonl_sha256": train_sha,
            "split_manifest_sha256": split_sha,
            "image_identity_manifest_sha256": identity_sha,
            "archive_sha256_from_previously_verified_receipt": EXPECTED_ARCHIVE_SHA256,
            "rows_ordered_image_ids_sha256": ordered_ids_sha,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--identity-manifest", type=Path, required=True)
    parser.add_argument("--download-receipt", type=Path, required=True)
    parser.add_argument("--image-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=BOOTSTRAP_REPEATS)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    result = audit_train_image_quality(
        args.train_jsonl.resolve(strict=True),
        args.split_manifest.resolve(strict=True),
        args.identity_manifest.resolve(strict=True),
        args.download_receipt.resolve(strict=True),
        args.image_archive.resolve(strict=True),
        bootstrap_repeats=args.bootstrap_repeats,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        json.dump(result, target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
