"""Extract pinned frozen DINOv2 spatial features for the Snapshot pilot."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
from PIL import Image

MODEL_DIR = Path(r"C:\CodexArtifacts\pretrained-reuse-r1\dinov2-small-audit-01\model")
MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
WEIGHT_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
COHORT_SHA256 = "b82c49ba9027fefa6118f3c63c35793ada36bb84745067bc0d5f1ab2dd806e3f"
IMAGE_BASE_URL = (
    "https://lilawildlife.blob.core.windows.net/lila-wildlife/snapshotserengeti-unzipped/"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_cohort_hash(path: Path, expected_sha256: str) -> str:
    """Verify a cohort against an explicit digest before loading model/media."""
    normalized = expected_sha256.casefold()
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise ValueError("expected cohort SHA-256 must contain exactly 64 hex characters")
    actual = sha256_file(path)
    if actual != normalized:
        raise ValueError("frozen cohort hash mismatch")
    return actual


def masked_image(image: Image.Image, *, bottom_fraction: float = 0.12) -> Image.Image:
    if not 0 <= bottom_fraction < 1:
        raise ValueError("bottom_fraction must be in [0, 1)")
    result = image.convert("RGB").copy()
    if bottom_fraction:
        top = int(result.height * (1 - bottom_fraction))
        result.paste((0, 0, 0), (0, top, result.width, result.height))
    return result


def event_rows(cohort: dict[str, Any], fold: str) -> list[dict[str, Any]]:
    queries = cohort["folds"][fold]["queries"]
    by_event: dict[str, dict[str, Any]] = {}
    for query in queries:
        event_id = str(query["event_id"])
        row = by_event.setdefault(
            event_id,
            {
                "event_id": event_id,
                "site_id": str(query["site_id"]),
                "image_paths": list(query["image_paths"]),
            },
        )
        if row["site_id"] != str(query["site_id"]) or row["image_paths"] != list(
            query["image_paths"]
        ):
            raise ValueError(f"conflicting media metadata for event {event_id}")
    return [by_event[key] for key in sorted(by_event)]


def validate_unique_media_ownership(folds: dict[str, list[dict[str, Any]]]) -> None:
    owner_by_path: dict[str, tuple[str, str]] = {}
    for fold, rows in folds.items():
        for row in rows:
            for path in row["image_paths"]:
                prior = owner_by_path.setdefault(path, (fold, row["event_id"]))
                if prior != (fold, row["event_id"]):
                    raise ValueError(f"media identity reused across events/folds: {path} ({prior})")


def fetch_image(
    relative_path: str, *, timeout: float = 45.0, retries: int = 5
) -> tuple[str, Image.Image, str, int]:
    normalized = relative_path.replace("\\", "/")
    if normalized.startswith("/") or ".." in Path(normalized).parts:
        raise ValueError(f"unsafe media path: {relative_path}")
    url = IMAGE_BASE_URL + urllib.parse.quote(normalized, safe="/")
    response = None
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=timeout)
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            break
        except requests.RequestException:
            if attempt + 1 == retries:
                raise
            time.sleep(min(2**attempt, 16))
    if response is None:
        raise RuntimeError("media request ended without a response")
    response.raise_for_status()
    payload = response.content
    image = Image.open(io.BytesIO(payload))
    image.load()
    if image.format != "JPEG":
        raise ValueError(f"expected JPEG media: {relative_path}")
    return relative_path, image.convert("RGB"), hashlib.sha256(payload).hexdigest(), len(payload)


def load_existing_events(
    fold_dir: Path, selected: list[dict[str, Any]], *, resume: bool
) -> dict[str, dict[str, Any]]:
    if not fold_dir.exists():
        return {}
    feature_files = {path.stem for path in fold_dir.glob("*.npy")}
    receipt_files = {path.stem for path in fold_dir.glob("*.json")}
    if feature_files != receipt_files:
        raise ValueError(f"unpaired partial features/receipts in {fold_dir}")
    if not feature_files:
        return {}
    if not resume:
        raise FileExistsError(f"partial output exists; pass --resume to verify it: {fold_dir}")
    rows_by_id = {row["event_id"]: row for row in selected}
    if not feature_files <= set(rows_by_id):
        raise ValueError(f"partial output has unexpected events in {fold_dir}")
    records = {}
    for event_id in sorted(feature_files):
        path = fold_dir / f"{event_id}.npy"
        record = json.loads((fold_dir / f"{event_id}.json").read_text(encoding="utf-8"))
        row = rows_by_id[event_id]
        if (
            record.get("event_id") != event_id
            or record.get("image_paths") != row["image_paths"]
            or record.get("site_id") != row["site_id"]
            or record.get("feature_sha256") != sha256_file(path)
            or record.get("feature_shape") != [257, 384]
            or record.get("feature_dtype") != "float16"
            or [item.get("path") for item in record.get("media", [])] != row["image_paths"]
        ):
            raise ValueError(f"partial event receipt failed validation: {event_id}")
        values = np.load(path, allow_pickle=False)
        if (
            values.shape != (257, 384)
            or values.dtype != np.float16
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"partial feature file failed validation: {event_id}")
        records[event_id] = record
    return records


def extract(args: argparse.Namespace) -> dict[str, Any]:
    cohort_path = Path(args.cohort)
    cohort_sha256 = validate_cohort_hash(cohort_path, args.cohort_sha256)
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    folds = {name: event_rows(cohort, name) for name in ("fit", "development")}
    validate_unique_media_ownership(folds)
    fit_events = {row["event_id"] for row in folds["fit"]}
    dev_events = {row["event_id"] for row in folds["development"]}
    fit_media = {path for row in folds["fit"] for path in row["image_paths"]}
    dev_media = {path for row in folds["development"] for path in row["image_paths"]}
    if fit_events & dev_events or fit_media & dev_media:
        raise ValueError("event or media identity overlap across frozen folds")

    from transformers import AutoImageProcessor, AutoModel

    weight_path = MODEL_DIR / "model.safetensors"
    if sha256_file(weight_path) != WEIGHT_SHA256:
        raise ValueError("pinned DINOv2 weight hash mismatch")
    device = torch.device(args.device)
    processor = AutoImageProcessor.from_pretrained(
        MODEL_DIR, local_files_only=True, trust_remote_code=False
    )
    model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
    model.eval().requires_grad_(False).to(device)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("DINOv2 encoder unexpectedly has trainable parameters")

    output = Path(args.output)
    if output.exists() and not args.resume:
        raise FileExistsError(f"output exists; use a fresh attempt or --resume: {output}")
    if (output / "feature-extraction-manifest.json").exists():
        raise FileExistsError("completed feature extraction is immutable")
    receipts: list[dict[str, Any]] = []
    total_bytes = 0
    for fold, rows in folds.items():
        selected = rows[: args.max_events_per_fold] if args.max_events_per_fold else rows
        fold_dir = output / fold
        fold_dir.mkdir(parents=True, exist_ok=True)
        existing = load_existing_events(fold_dir, selected, resume=args.resume)
        receipts.extend(
            existing[row["event_id"]] for row in selected if row["event_id"] in existing
        )
        total_bytes += sum(
            sum(item["bytes"] for item in record["media"]) for record in existing.values()
        )
        selected = [row for row in selected if row["event_id"] not in existing]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0, len(selected), args.events_per_batch):
                event_batch = selected[start : start + args.events_per_batch]
                image_owner = [
                    (row_index, image_index, path)
                    for row_index, row in enumerate(event_batch)
                    for image_index, path in enumerate(row["image_paths"])
                ]
                media = list(pool.map(fetch_image, [entry[2] for entry in image_owner]))
                processed = [masked_image(item[1]) for item in media]
                image_features = []
                for batch_start in range(0, len(processed), args.image_batch_size):
                    pixel_values = processor(
                        images=processed[batch_start : batch_start + args.image_batch_size],
                        return_tensors="pt",
                    )["pixel_values"].to(device)
                    with torch.inference_mode():
                        hidden = model(pixel_values=pixel_values).last_hidden_state
                    if hidden.shape[1:] != (257, 384) or not torch.isfinite(hidden).all():
                        raise ValueError(f"unexpected or non-finite DINOv2 output in {fold}")
                    image_features.extend(hidden.float().cpu().numpy())
                for row_index, row in enumerate(event_batch):
                    indexed = [
                        image_features[position]
                        for position, entry in enumerate(image_owner)
                        if entry[0] == row_index
                    ]
                    event_features = np.stack(indexed).mean(axis=0).astype(np.float16)
                    feature_path = fold_dir / f"{row['event_id']}.npy"
                    receipt_path = fold_dir / f"{row['event_id']}.json"
                    np.save(feature_path, event_features, allow_pickle=False)
                    event_media = [
                        {
                            "path": entry[2],
                            "sha256": media[position][2],
                            "bytes": media[position][3],
                        }
                        for position, entry in enumerate(image_owner)
                        if entry[0] == row_index
                    ]
                    record = {
                        **row,
                        "feature_file": feature_path.name,
                        "feature_sha256": sha256_file(feature_path),
                        "feature_shape": list(event_features.shape),
                        "feature_dtype": str(event_features.dtype),
                        "frame_count": len(event_media),
                        "media": event_media,
                        "preprocessing": (
                            "RGB; black-mask bottom 12%; pinned DINOv2 processor; "
                            "mean all event frames per spatial token"
                        ),
                    }
                    receipt_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                    receipts.append(record)
                    total_bytes += sum(item["bytes"] for item in event_media)
                completed = min(start + len(event_batch), len(selected))
                previous = completed - len(event_batch)
                crossed_interval = (
                    completed // args.progress_every > previous // args.progress_every
                )
                if crossed_interval or completed == len(selected):
                    print(
                        f"{fold}: {completed}/{len(selected)} events; {total_bytes} media bytes",
                        flush=True,
                    )
    summary = {
        "schema_version": 1,
        "cohort_sha256": cohort_sha256,
        "model_revision": MODEL_REVISION,
        "model_weight_sha256": WEIGHT_SHA256,
        "device": str(device),
        "status": "SMOKE_ONLY" if args.max_events_per_fold else "FEATURE_EXTRACTION_COMPLETE",
        "selected_events": len(receipts),
        "unique_media_paths": len(
            {item["path"] for record in receipts for item in record["media"]}
        ),
        "media_bytes": total_bytes,
        "feature_records": receipts,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "feature-extraction-manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--cohort-sha256", default=COHORT_SHA256)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--events-per-batch", type=int, default=8)
    parser.add_argument("--image-batch-size", type=int, default=16)
    parser.add_argument("--max-events-per-fold", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.events_per_batch, args.image_batch_size, args.progress_every) < 1:
        raise ValueError("worker, batch, and progress arguments must be positive")
    extract(args)


if __name__ == "__main__":
    main()
