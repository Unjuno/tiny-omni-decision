"""One-time, no-selection assessment of the frozen VizWiz Path A paired readout."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.audit_vizwiz_publisher_validation import (
    PINNED_DEVELOPMENT_VALIDATION_JSONL_SHA256,
    PINNED_TRAIN_JSONL_SHA256,
    PINNED_VALIDATION_JSON_SHA256,
    sha256_file,
)
from scripts.audit_vizwiz_publisher_validation_media import (
    PINNED_TRAIN_ANNOTATION_SHA256,
    PINNED_TRAIN_IMAGE_ARCHIVE_SHA256,
    PINNED_TRAIN_IMAGE_IDENTITIES_SHA256,
    VAL_IMAGE_BYTES,
    VAL_IMAGE_ETAG,
    VAL_IMAGE_URL,
)
from scripts.audit_vizwiz_train_annotations import (
    _answerability_vote_summary,
    normalize_text,
)

PINNED_PAIRED_CHECKPOINT_SHA256 = (
    "28bc2edfd806c670f5120947f7038c993eb2c4b69c724cdd7f2a9a5403d01c69"
)
PINNED_ENCODER_REFERENCE_METADATA_SHA256 = (
    "ec953b65ff8f62b07bc81a6aabfb5bbdf11f2a991bddc418ed72935fd02c299d"
)
ALLOWED_TEXT_HEAD_KEYS = {
    "classifier.bias",
    "classifier.weight",
    "pooler.dense.bias",
    "pooler.dense.weight",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_encoder_reference_metadata(
    metadata: dict[str, Any],
    dino_component_hashes: dict[str, str],
    text_component_hashes: dict[str, str],
) -> None:
    expected = {
        "dino": {
            "repo": "facebook/dinov2-small",
            "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
            "weights_sha256": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
        },
        "text": {
            "repo": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
            "revision": "262ae02f29173eec1c250f90804dc7edc677dcff",
            "weights_sha256": "56b89067a4e60362f498f39b7067020911618fad37d64fa23a5f959a04fd4080",
        },
    }
    for name, pins in expected.items():
        actual = metadata.get(name, {})
        if any(actual.get(key) != value for key, value in pins.items()):
            raise ValueError(f"reference {name} checkpoint metadata differs from pin")
    if metadata["dino"].get("non_weight_file_sha256") != dino_component_hashes:
        raise ValueError("DINOv2 processor/config files differ from feature reference")
    if metadata["text"].get("non_weight_file_sha256") != text_component_hashes:
        raise ValueError("DeBERTa tokenizer/config files differ from feature reference")


def _question_strata(
    rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    development_rows: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    train_questions = {normalize_text(row["question"]) for row in train_rows}
    development_questions = {
        normalize_text(row["question"]) for row in development_rows
    }
    normalized = [normalize_text(row["question"]) for row in rows]
    return {
        "train_question_seen": np.asarray(
            [question in train_questions for question in normalized], dtype=bool
        ),
        "development_question_seen_only": np.asarray(
            [
                question not in train_questions and question in development_questions
                for question in normalized
            ],
            dtype=bool,
        ),
        "question_unseen_in_train_and_development": np.asarray(
            [
                question not in train_questions and question not in development_questions
                for question in normalized
            ],
            dtype=bool,
        ),
    }


def _summarize_predictions(
    probabilities: np.ndarray,
    rows: list[dict[str, Any]],
    strata: dict[str, np.ndarray],
) -> dict[str, Any]:
    from tiny_omni_decision.vizwiz_path_a import classification_metrics

    targets = np.asarray([row["answerable"] for row in rows], dtype=np.int64)
    result: dict[str, Any] = {
        "overall": classification_metrics(probabilities, targets),
        "by_answer_type": {},
        "by_crowd_status": {},
        "by_question_stratum": {},
    }
    answer_types = sorted({row["answer_type"] for row in rows})
    for answer_type in answer_types:
        mask = np.asarray([row["answer_type"] == answer_type for row in rows])
        result["by_answer_type"][answer_type] = {
            "rows": int(mask.sum()),
            **classification_metrics(probabilities[mask], targets[mask]),
        }
    status_names = {"agree": "agree", "tie": "tie", "conflict": "conflict"}
    statuses = [
        _answerability_vote_summary(row["answerable"], row["answers"])[1]
        for row in rows
    ]
    for status in sorted(status_names.values()):
        mask = np.asarray([value == status for value in statuses])
        if mask.any():
            result["by_crowd_status"][status] = {
                "rows": int(mask.sum()),
                **classification_metrics(probabilities[mask], targets[mask]),
            }
    for name, mask in strata.items():
        result["by_question_stratum"][name] = {
            "rows": int(mask.sum()),
            **classification_metrics(probabilities[mask], targets[mask]),
        }
    return result


def _write_predictions(
    path: Path,
    probabilities: np.ndarray,
    rows: dict[str, np.ndarray],
    image_hashes: np.ndarray,
    *,
    condition: str,
) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for index, probability in enumerate(probabilities):
            record = {
                "row_index": index,
                "question_group_sha256": str(rows["question_group_sha256"][index]),
                "image_asset_sha256": str(
                    image_hashes[rows["image_index"][index]]
                ),
                "condition": condition,
                "target": int(rows["target"][index]),
                "probabilities_unanswerable_answerable": [
                    float(value) for value in probability
                ],
            }
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def evaluate_once(
    *,
    archive_path: Path,
    image_receipt_path: Path,
    validation_json_path: Path,
    validation_identities_path: Path,
    train_identities_path: Path,
    encoder_reference_metadata_path: Path,
    train_jsonl_path: Path,
    development_jsonl_path: Path,
    media_audit_summary_path: Path,
    dino_model_path: Path,
    text_model_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    device_name: str = "auto",
    image_batch_size: int = 8,
    text_batch_size: int = 16,
) -> dict[str, Any]:
    import torch
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    from scripts.extract_vizwiz_frozen_features import (
        DINO_REVISION,
        DINO_SHA256,
        TEXT_REVISION,
        TEXT_SHA256,
        _component_hashes,
        _encode_split_rows,
        _extract_image_features,
        _extract_question_features,
    )
    from scripts.train_vizwiz_path_a import _evaluate
    from tiny_omni_decision.vizwiz_path_a import (
        VizWizFusionReadout,
        image_derangement,
    )

    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite evaluation: {output_dir}")
    repository_root = Path(__file__).resolve().parents[1]
    resolved_output = output_dir.resolve()
    if resolved_output == repository_root or repository_root in resolved_output.parents:
        raise ValueError("model-evaluation artifacts must remain outside the repository")

    receipt = _load_json(image_receipt_path)
    if (
        receipt.get("source_url") != VAL_IMAGE_URL
        or receipt.get("bytes") != VAL_IMAGE_BYTES
        or receipt.get("etag") != VAL_IMAGE_ETAG
        or sha256_file(archive_path) != receipt.get("sha256")
    ):
        raise ValueError("validation image archive receipt or hash failed")
    if sha256_file(validation_json_path) != PINNED_VALIDATION_JSON_SHA256:
        raise ValueError("publisher validation annotation hash mismatch")
    if sha256_file(train_jsonl_path) != PINNED_TRAIN_JSONL_SHA256:
        raise ValueError("frozen train split hash mismatch")
    if sha256_file(development_jsonl_path) != PINNED_DEVELOPMENT_VALIDATION_JSONL_SHA256:
        raise ValueError("frozen development validation hash mismatch")
    if sha256_file(checkpoint_path) != PINNED_PAIRED_CHECKPOINT_SHA256:
        raise ValueError("selected paired checkpoint hash mismatch")
    if sha256_file(dino_model_path / "model.safetensors") != DINO_SHA256:
        raise ValueError("DINOv2 weight hash mismatch")
    if sha256_file(text_model_path / "model.safetensors") != TEXT_SHA256:
        raise ValueError("DeBERTa weight hash mismatch")
    if (
        sha256_file(encoder_reference_metadata_path)
        != PINNED_ENCODER_REFERENCE_METADATA_SHA256
    ):
        raise ValueError("encoder reference metadata hash mismatch")
    validate_encoder_reference_metadata(
        _load_json(encoder_reference_metadata_path),
        _component_hashes(dino_model_path),
        _component_hashes(text_model_path),
    )
    identities = _load_json(validation_identities_path)
    image_hashes_by_filename = identities.get("image_id_to_sha256")
    if not isinstance(image_hashes_by_filename, dict):
        raise ValueError("validation media identity manifest lacks image hashes")
    if (
        identities.get("archive_sha256") != receipt.get("sha256")
        or identities.get("publisher_validation_json_sha256")
        != PINNED_VALIDATION_JSON_SHA256
    ):
        raise ValueError("validation media identity manifest provenance mismatch")
    media_audit = _load_json(media_audit_summary_path)
    if (
        media_audit.get("archive_sha256") != receipt.get("sha256")
        or media_audit.get("frozen_train_identity_sha256")
        != PINNED_TRAIN_IMAGE_IDENTITIES_SHA256
        or media_audit.get("validation_unique_media_hashes_in_train") != 0
    ):
        raise ValueError("media-overlap audit is incomplete or reports train overlap")
    if sha256_file(train_identities_path) != PINNED_TRAIN_IMAGE_IDENTITIES_SHA256:
        raise ValueError("frozen train media identity hash mismatch")
    train_identities = _load_json(train_identities_path)
    if train_identities.get("archive_sha256") != PINNED_TRAIN_IMAGE_ARCHIVE_SHA256:
        raise ValueError("frozen train image archive provenance mismatch")
    if (
        train_identities.get("annotation_train_json_sha256")
        != PINNED_TRAIN_ANNOTATION_SHA256
    ):
        raise ValueError("frozen train annotation provenance mismatch")
    if set(image_hashes_by_filename.values()) & set(
        train_identities.get("image_id_to_sha256", {}).values()
    ):
        raise ValueError("exact validation/train media overlap detected")
    validation_rows = _load_json(validation_json_path)
    if set(image_hashes_by_filename) != {row["image"] for row in validation_rows}:
        raise ValueError("validation image identity manifest does not match annotation IDs")
    train_rows = [
        json.loads(line)
        for line in train_jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    development_rows = [
        json.loads(line)
        for line in development_jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    strata = _question_strata(validation_rows, train_rows, development_rows)

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(2)
    torch.manual_seed(17017)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    output_dir.mkdir(parents=True)
    start = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(
        dino_model_path, local_files_only=True, trust_remote_code=False
    )
    dino, dino_loading = AutoModel.from_pretrained(
        dino_model_path,
        local_files_only=True,
        trust_remote_code=False,
        output_loading_info=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        text_model_path, local_files_only=True, trust_remote_code=False
    )
    text_encoder, text_loading = AutoModel.from_pretrained(
        text_model_path,
        local_files_only=True,
        trust_remote_code=False,
        output_loading_info=True,
    )
    loading_keys = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    if any(dino_loading[key] for key in loading_keys):
        raise ValueError("DINOv2 checkpoint did not load exactly")
    if (
        text_loading["missing_keys"]
        or text_loading["mismatched_keys"]
        or text_loading["error_msgs"]
        or set(text_loading["unexpected_keys"]) != ALLOWED_TEXT_HEAD_KEYS
    ):
        raise ValueError("DeBERTa checkpoint has an unexpected encoder/head layout")
    dino.to(device).eval()
    text_encoder.to(device).eval()
    for model in (dino, text_encoder):
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    with zipfile.ZipFile(archive_path) as archive:
        image_hashes, image_features = _extract_image_features(
            archive=archive,
            identities={"image_id_to_sha256": image_hashes_by_filename},
            image_processor=processor,
            model=dino,
            device=device,
            batch_size=image_batch_size,
        )
    question_texts = sorted({row["question"] for row in validation_rows})
    question_hashes, question_features = _extract_question_features(
        questions=question_texts,
        tokenizer=tokenizer,
        model=text_encoder,
        device=device,
        batch_size=text_batch_size,
        max_length=96,
    )
    image_index = {digest: index for index, digest in enumerate(image_hashes)}
    question_index = {digest: index for index, digest in enumerate(question_hashes)}
    rows = _encode_split_rows(
        validation_rows,
        image_hashes=image_hashes_by_filename,
        image_index=image_index,
        question_index=question_index,
    )
    rows["target"] = np.asarray([row["answerable"] for row in validation_rows], dtype=np.int64)

    image_tensor = torch.from_numpy(image_features.astype(np.float32)).to(device)
    question_tensor = torch.from_numpy(question_features.astype(np.float32)).to(device)
    readout = VizWizFusionReadout().to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    readout.load_state_dict(state, strict=True)
    if any(parameter.requires_grad for parameter in dino.parameters()) or any(
        parameter.requires_grad for parameter in text_encoder.parameters()
    ):
        raise AssertionError("frozen encoders became trainable")

    probabilities, gates = _evaluate(
        readout,
        mode="paired",
        image_features=image_tensor,
        question_features=question_tensor,
        rows=rows,
        device=device,
    )
    image_order = image_derangement(rows["image_index"])
    shuffled_rows = dict(rows)
    shuffled_rows["image_index"] = rows["image_index"][image_order]
    shuffled_probabilities, _ = _evaluate(
        readout,
        mode="paired",
        image_features=image_tensor,
        question_features=question_tensor,
        rows=shuffled_rows,
        device=device,
    )
    image_sha_by_index = np.asarray(image_hashes)
    _write_predictions(
        output_dir / "matched-predictions.jsonl",
        probabilities,
        rows,
        image_sha_by_index,
        condition="matched_image_and_question",
    )
    _write_predictions(
        output_dir / "shuffled-image-predictions.jsonl",
        shuffled_probabilities,
        shuffled_rows,
        image_sha_by_index,
        condition="same_model_deterministic_image_derangement",
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "purpose": "one-time exposed publisher-validation assessment; no model selection",
        "validation_is_blind": False,
        "validation_rows": len(validation_rows),
        "unique_validation_image_files": len(image_hashes_by_filename),
        "unique_validation_media_hashes": len(set(image_hashes_by_filename.values())),
        "unique_question_strings": len(question_hashes),
        "publisher_validation_json_sha256": PINNED_VALIDATION_JSON_SHA256,
        "image_archive_sha256": receipt["sha256"],
        "validation_identity_manifest_sha256": sha256_file(validation_identities_path),
        "frozen_train_jsonl_sha256": sha256_file(train_jsonl_path),
        "frozen_development_validation_jsonl_sha256": sha256_file(development_jsonl_path),
        "dino_revision": DINO_REVISION,
        "dino_weights_sha256": DINO_SHA256,
        "text_revision": TEXT_REVISION,
        "text_weights_sha256": TEXT_SHA256,
        "paired_checkpoint_sha256": PINNED_PAIRED_CHECKPOINT_SHA256,
        "encoder_reference_metadata_sha256": PINNED_ENCODER_REFERENCE_METADATA_SHA256,
        "device": str(device),
        "batch_sizes": {"images": image_batch_size, "text": text_batch_size},
        "trainable_parameters": sum(parameter.numel() for parameter in readout.parameters()),
        "frozen_encoder_parameters": sum(
            parameter.numel()
            for model in (dino, text_encoder)
            for parameter in model.parameters()
        ),
        "loaded_model_parameters": sum(
            parameter.numel()
            for model in (dino, text_encoder, readout)
            for parameter in model.parameters()
        ),
        "quantization": "none",
        "model_dtypes": {
            "dino": str(next(dino.parameters()).dtype),
            "text_encoder": str(next(text_encoder.parameters()).dtype),
            "readout": str(next(readout.parameters()).dtype),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "numpy": importlib.metadata.version("numpy"),
            "pillow": importlib.metadata.version("Pillow"),
            "cuda_runtime": torch.version.cuda,
            "gpu_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else None
            ),
        },
        "matched": {
            **_summarize_predictions(probabilities, validation_rows, strata),
            "mean_question_gate": float(gates[:, 0].mean()),
            "mean_image_gate": float(gates[:, 1].mean()),
        },
        "shuffled_image": _summarize_predictions(
            shuffled_probabilities, validation_rows, strata
        ),
        "runtime_seconds": time.perf_counter() - start,
        "peak_vram_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "checkpoint_selection_rule": (
            "unchanged internal-development minimum NLL; "
            "no publisher-validation selection"
        ),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--image-receipt", type=Path, required=True)
    parser.add_argument("--publisher-val-json", type=Path, required=True)
    parser.add_argument("--validation-identities", type=Path, required=True)
    parser.add_argument("--train-identities", type=Path, required=True)
    parser.add_argument("--encoder-reference-metadata", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--development-jsonl", type=Path, required=True)
    parser.add_argument("--media-audit-summary", type=Path, required=True)
    parser.add_argument("--dino-model", type=Path, required=True)
    parser.add_argument("--text-model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--image-batch-size", type=int, default=8)
    parser.add_argument("--text-batch-size", type=int, default=16)
    args = parser.parse_args()
    result = evaluate_once(
        archive_path=args.archive,
        image_receipt_path=args.image_receipt,
        validation_json_path=args.publisher_val_json,
        validation_identities_path=args.validation_identities,
        train_identities_path=args.train_identities,
        encoder_reference_metadata_path=args.encoder_reference_metadata,
        train_jsonl_path=args.train_jsonl,
        development_jsonl_path=args.development_jsonl,
        media_audit_summary_path=args.media_audit_summary,
        dino_model_path=args.dino_model,
        text_model_path=args.text_model,
        checkpoint_path=args.checkpoint,
        output_dir=args.output,
        device_name=args.device,
        image_batch_size=args.image_batch_size,
        text_batch_size=args.text_batch_size,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
