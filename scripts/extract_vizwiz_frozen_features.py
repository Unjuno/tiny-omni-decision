"""Extract pinned frozen DINOv2/DeBERTa features for the admitted VizWiz split."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
import zipfile
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from scripts.audit_vizwiz_train_annotations import (
    ANSWER_TYPES,
    _answerability_vote_summary,
    normalize_text,
)
from scripts.download_vizwiz_train_images import (
    IMAGE_ARCHIVE_BYTES,
    IMAGE_ARCHIVE_ETAG,
    IMAGE_ARCHIVE_URL,
)
from tiny_omni_decision.dinov2_features import spatial_cells

DINO_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINO_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
TEXT_REVISION = "262ae02f29173eec1c250f90804dc7edc677dcff"
TEXT_SHA256 = "56b89067a4e60362f498f39b7067020911618fad37d64fa23a5f959a04fd4080"
ANSWER_TYPE_IDS = {name: index for index, name in enumerate(sorted(ANSWER_TYPES))}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _component_hashes(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): sha256_file(path)
        for path in sorted(directory.rglob("*"), key=lambda item: item.as_posix())
        if path.is_file() and path.name != "model.safetensors"
    }


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError(f"empty split: {path}")
    for row in rows:
        if (
            not isinstance(row.get("question"), str)
            or type(row.get("answerable")) is not int
            or row["answerable"] not in {0, 1}
            or not isinstance(row.get("image"), str)
        ):
            raise ValueError("split row has an invalid Decision target or input")
    return rows


def _encode_split_rows(
    rows: list[dict[str, Any]],
    *,
    image_hashes: dict[str, str],
    image_index: dict[str, int],
    question_index: dict[str, int],
) -> dict[str, np.ndarray]:
    image_indices = []
    question_indices = []
    group_hashes = []
    crowd_votes = []
    crowd_status = []
    targets = []
    answer_type_ids = []
    status_ids = {"agree": 0, "conflict": 1, "tie": 2}
    for row in rows:
        asset_hash = image_hashes[row["image"]]
        question_hash = sha256_bytes(row["question"].encode("utf-8"))
        votes, status = _answerability_vote_summary(row["answerable"], row["answers"])
        image_indices.append(image_index[asset_hash])
        question_indices.append(question_index[question_hash])
        group_hashes.append(sha256_bytes(normalize_text(row["question"]).encode("utf-8")))
        crowd_votes.append(votes)
        crowd_status.append(status_ids[status])
        targets.append(row["answerable"])
        answer_type_ids.append(ANSWER_TYPE_IDS[row["answer_type"]])
    return {
        "image_index": np.asarray(image_indices, dtype=np.int32),
        "question_index": np.asarray(question_indices, dtype=np.int32),
        "question_group_sha256": np.asarray(group_hashes, dtype="U64"),
        "crowd_unanswerable_votes": np.asarray(crowd_votes, dtype=np.int8),
        "crowd_status": np.asarray(crowd_status, dtype=np.int8),
        "answer_type": np.asarray(answer_type_ids, dtype=np.int8),
        "target": np.asarray(targets, dtype=np.int64),
    }


def _preflight(
    *,
    split_dir: Path,
    archive_path: Path,
    receipt_path: Path,
    identities_path: Path,
    dino_dir: Path,
    text_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    manifest_path = split_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    identities = json.loads(identities_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("unexpected split manifest schema")
    if identities.get("schema_version") != 1:
        raise ValueError("unexpected image identity schema")
    if sha256_file(identities_path) != manifest.get("image_identity_manifest_sha256"):
        raise ValueError("image identity manifest hash differs from frozen split")
    if identities.get("archive_sha256") != receipt.get("sha256"):
        raise ValueError("image identity archive hash differs from download receipt")
    if sha256_file(archive_path) != receipt.get("sha256"):
        raise ValueError("image archive hash differs from download receipt")
    if receipt.get("bytes") != archive_path.stat().st_size:
        raise ValueError("image archive byte length differs from receipt")
    if (
        receipt.get("bytes") != IMAGE_ARCHIVE_BYTES
        or receipt.get("etag") != IMAGE_ARCHIVE_ETAG
        or receipt.get("source_url") != IMAGE_ARCHIVE_URL
    ):
        raise ValueError("image archive receipt does not match the pinned official source")
    if manifest.get("source_train_json_sha256") != identities.get(
        "annotation_train_json_sha256"
    ):
        raise ValueError("source annotation hash differs from image identities")
    if sha256_file(dino_dir / "model.safetensors") != DINO_SHA256:
        raise ValueError("DINOv2 checkpoint hash mismatch")
    if sha256_file(text_dir / "model.safetensors") != TEXT_SHA256:
        raise ValueError("DeBERTa checkpoint hash mismatch")

    split_rows = {
        name: _load_rows(split_dir / f"{name}.jsonl") for name in ("train", "validation")
    }
    image_hashes = identities.get("image_id_to_sha256", {})
    normalized_questions: dict[str, set[str]] = {}
    image_groups: dict[str, set[str]] = {}
    for name, rows in split_rows.items():
        file_hash = sha256_file(split_dir / f"{name}.jsonl")
        expected = manifest.get("files", {}).get(f"{name}.jsonl", {})
        if file_hash != expected.get("sha256"):
            raise ValueError(f"{name} split hash differs from frozen manifest")
        questions = {normalize_text(row["question"]) for row in rows}
        assets = set()
        for row in rows:
            if row["image"] not in image_hashes:
                raise ValueError("split image is absent from exact-media identity map")
            assets.add(image_hashes[row["image"]])
        normalized_questions[name] = questions
        image_groups[name] = assets
    if normalized_questions["train"] & normalized_questions["validation"]:
        raise ValueError("normalized question overlap in frozen split")
    if image_groups["train"] & image_groups["validation"]:
        raise ValueError("exact-media overlap in frozen split")
    if manifest.get("publisher_validation_or_test_annotations_loaded") is not False:
        raise ValueError("split manifest does not certify publisher evaluation isolation")
    return manifest, identities, split_rows


def _extract_image_features(
    *,
    archive: zipfile.ZipFile,
    identities: dict[str, Any],
    image_processor: Any,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
) -> tuple[list[str], np.ndarray]:
    expected = identities["image_id_to_sha256"]
    chosen: dict[str, str] = {}
    for filename, digest in expected.items():
        chosen.setdefault(digest, filename)
    wanted = set(chosen.values())
    members: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        filename = Path(info.filename).name
        if filename in wanted:
            if filename in members:
                raise ValueError("duplicate annotated image path in archive")
            members[filename] = info
    if wanted != set(members):
        raise ValueError("one or more exact-media image assets are absent from archive")

    digest_to_file = {digest: filename for digest, filename in chosen.items()}
    ordered_hashes = sorted(digest_to_file)
    arrays = []
    entries = [
        (digest_to_file[digest], digest, members[digest_to_file[digest]])
        for digest in ordered_hashes
    ]
    start = time.perf_counter()
    for offset in range(0, len(entries), batch_size):
        batch = entries[offset : offset + batch_size]
        images = []
        for filename, digest, info in batch:
            payload = archive.read(info)
            if sha256_bytes(payload) != digest:
                raise ValueError(f"image identity changed during extraction: {filename}")
            with Image.open(BytesIO(payload)) as image:
                image.load()
                if image.format != "JPEG":
                    raise ValueError(f"annotated image is not JPEG: {filename}")
                images.append(image.convert("RGB"))
        inputs = image_processor(images=images, return_tensors="pt").to(device)
        with torch.inference_mode():
            tokens = model(**inputs).last_hidden_state.float().cpu().numpy()
        cells = spatial_cells(tokens).astype(np.float16)
        if cells.shape != (len(batch), 17, 384) or not np.isfinite(cells).all():
            raise ValueError("DINOv2 feature shape or numeric check failed")
        arrays.append(cells)
        if (offset // batch_size) % 128 == 0:
            print(
                json.dumps(
                    {
                        "stage": "images",
                        "completed_unique_assets": offset + len(batch),
                        "total_unique_assets": len(entries),
                        "elapsed_seconds": round(time.perf_counter() - start, 1),
                    }
                ),
                flush=True,
            )
    return ordered_hashes, np.concatenate(arrays, axis=0)


def _extract_question_features(
    *,
    questions: list[str],
    tokenizer: Any,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> tuple[list[str], np.ndarray]:
    key_to_text = {sha256_bytes(q.encode("utf-8")): q for q in questions}
    ordered_hashes = sorted(key_to_text)
    values = []
    start = time.perf_counter()
    for offset in range(0, len(ordered_hashes), batch_size):
        hashes = ordered_hashes[offset : offset + batch_size]
        texts = [key_to_text[key] for key in hashes]
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            features = model(**inputs).last_hidden_state[:, 0].float().cpu().numpy()
        if features.shape != (len(hashes), 384) or not np.isfinite(features).all():
            raise ValueError("DeBERTa question feature shape or numeric check failed")
        values.append(features.astype(np.float16))
        if offset % (batch_size * 128) == 0:
            print(
                json.dumps(
                    {
                        "stage": "questions",
                        "completed_unique_questions": offset + len(hashes),
                        "total_unique_questions": len(ordered_hashes),
                        "elapsed_seconds": round(time.perf_counter() - start, 1),
                    }
                ),
                flush=True,
            )
    return ordered_hashes, np.concatenate(values, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "split-dir",
        "archive",
        "receipt",
        "identities",
        "dino-model",
        "text-model",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--image-batch-size", type=int, default=8)
    parser.add_argument("--text-batch-size", type=int, default=16)
    parser.add_argument("--max-question-tokens", type=int, default=96)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite feature cache: {args.output}")
    repository_root = Path(__file__).resolve().parents[1]
    resolved_output = args.output.resolve()
    if resolved_output == repository_root or repository_root in resolved_output.parents:
        raise ValueError("feature cache must be written outside the repository")
    if min(args.image_batch_size, args.text_batch_size) < 1:
        raise ValueError("batch sizes must be positive")
    if args.max_question_tokens < 2 or args.max_question_tokens > 512:
        raise ValueError("question token limit must be in [2,512]")

    manifest, identities, splits = _preflight(
        split_dir=args.split_dir,
        archive_path=args.archive,
        receipt_path=args.receipt,
        identities_path=args.identities,
        dino_dir=args.dino_model,
        text_dir=args.text_model,
    )
    rows = [*splits["train"], *splits["validation"]]
    question_texts = sorted({row["question"] for row in rows})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started_utc = datetime.now(UTC)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    args.output.mkdir(parents=True)

    image_processor = AutoImageProcessor.from_pretrained(
        args.dino_model, local_files_only=True, trust_remote_code=False
    )
    dino, dino_loading = AutoModel.from_pretrained(
        args.dino_model,
        local_files_only=True,
        trust_remote_code=False,
        output_loading_info=True,
    )
    dino = dino.to(device)
    text_tokenizer = AutoTokenizer.from_pretrained(
        args.text_model, local_files_only=True, trust_remote_code=False
    )
    text_encoder, text_loading = AutoModel.from_pretrained(
        args.text_model,
        local_files_only=True,
        trust_remote_code=False,
        output_loading_info=True,
    )
    text_encoder = text_encoder.to(device)
    allowed_text_head_keys = {
        "classifier.bias",
        "classifier.weight",
        "pooler.dense.bias",
        "pooler.dense.weight",
    }
    loading_keys = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    if any(dino_loading[key] for key in loading_keys):
        raise ValueError("DINOv2 local checkpoint did not load exactly")
    if (
        text_loading["missing_keys"]
        or text_loading["mismatched_keys"]
        or text_loading["error_msgs"]
        or set(text_loading["unexpected_keys"]) != allowed_text_head_keys
    ):
        raise ValueError("DeBERTa encoder checkpoint differs from the audited head layout")
    for model in (dino, text_encoder):
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    with zipfile.ZipFile(args.archive) as archive:
        image_hashes, image_features = _extract_image_features(
            archive=archive,
            identities=identities,
            image_processor=image_processor,
            model=dino,
            device=device,
            batch_size=args.image_batch_size,
        )
    question_hashes, question_features = _extract_question_features(
        questions=question_texts,
        tokenizer=text_tokenizer,
        model=text_encoder,
        device=device,
        batch_size=args.text_batch_size,
        max_length=args.max_question_tokens,
    )

    np.savez(
        args.output / "image-features.npz",
        asset_sha256=np.asarray(image_hashes, dtype="U64"),
        spatial_tokens=image_features,
    )
    np.savez(
        args.output / "question-features.npz",
        question_sha256=np.asarray(question_hashes, dtype="U64"),
        cls_features=question_features,
    )
    image_index = {digest: index for index, digest in enumerate(image_hashes)}
    question_index = {digest: index for index, digest in enumerate(question_hashes)}
    for name, split_rows in splits.items():
        np.savez(
            args.output / f"{name}-rows.npz",
            **_encode_split_rows(
                split_rows,
                image_hashes=identities["image_id_to_sha256"],
                image_index=image_index,
                question_index=question_index,
            ),
        )

    hashes = {
        path.name: sha256_file(path)
        for path in sorted(args.output.glob("*.npz"), key=lambda item: item.name)
    }
    parameter_counts = {
        "dinov2_frozen_parameters": sum(parameter.numel() for parameter in dino.parameters()),
        "deberta_frozen_parameters": sum(
            parameter.numel() for parameter in text_encoder.parameters()
        ),
    }
    metadata = {
        "status": "FEATURES_READY_NO_FIT",
        "started_utc": started_utc.isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "peak_vram_bytes": (
            int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
        ),
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "source_train_json_sha256": manifest["source_train_json_sha256"],
        "split_manifest_sha256": sha256_file(args.split_dir / "manifest.json"),
        "image_identity_manifest_sha256": sha256_file(args.identities),
        "archive_sha256": identities["archive_sha256"],
        "archive_etag": IMAGE_ARCHIVE_ETAG,
        "archive_source_url": IMAGE_ARCHIVE_URL,
        "archive_expected_bytes": IMAGE_ARCHIVE_BYTES,
        "archive_unannotated_members_used": False,
        "dino": {
            "repo": "facebook/dinov2-small",
            "revision": DINO_REVISION,
            "weights_sha256": DINO_SHA256,
            "feature_shape": [17, 384],
            "parameters": parameter_counts["dinov2_frozen_parameters"],
            "non_weight_file_sha256": _component_hashes(args.dino_model),
            "loading_info": {
                key: sorted(dino_loading[key])
                for key in loading_keys
            },
        },
        "text": {
            "repo": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
            "revision": TEXT_REVISION,
            "weights_sha256": TEXT_SHA256,
            "feature": "last_hidden_state CLS token",
            "max_question_tokens": args.max_question_tokens,
            "parameters": parameter_counts["deberta_frozen_parameters"],
            "non_weight_file_sha256": _component_hashes(args.text_model),
            "loading_info": {
                key: sorted(text_loading[key])
                for key in loading_keys
            },
        },
        "frozen_parameters": parameter_counts,
        "unique_image_assets": len(image_hashes),
        "unique_exact_question_strings": len(question_hashes),
        "answer_type_ids": ANSWER_TYPE_IDS,
        "train_rows": len(splits["train"]),
        "validation_rows": len(splits["validation"]),
        "feature_file_sha256": hashes,
        "raw_questions_or_pixels_written": False,
    }
    (args.output / "feature-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
