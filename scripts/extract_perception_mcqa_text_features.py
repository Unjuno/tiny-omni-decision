"""Extract label-free, frozen BERT-Mini features for question/option pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "google/bert_uncased_L-4_H-256_A-4"
MODEL_REVISION = "387825ce42dbb39b87911cdf8e383ee3b25184f8"
MODEL_PARAMETERS = 11_170_560
CHECKPOINT_SHA256 = "01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4"
FEATURE_DIMENSION = 256
MAX_LENGTH = 128


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def build_unique_text_pairs(
    train_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]]
) -> tuple[list[tuple[str, str]], dict[str, list[list[int]]]]:
    pairs: list[tuple[str, str]] = []
    indices: dict[tuple[str, str], int] = {}
    row_indices: dict[str, list[list[int]]] = {"train": [], "validation": []}
    for split, rows in (("train", train_rows), ("validation", validation_rows)):
        sample_ids = set()
        for row in rows:
            sample_id = str(row["sample_id"])
            if sample_id in sample_ids:
                raise ValueError(f"duplicate {split} sample ID: {sample_id}")
            sample_ids.add(sample_id)
            question = str(row["question"])
            if not question.strip() or len(row["options"]) != 3:
                raise ValueError(f"invalid question/options in {split}:{sample_id}")
            option_indices = []
            for option in row["options"]:
                pair = (question, str(option))
                if not pair[1].strip():
                    raise ValueError(f"empty option in {split}:{sample_id}")
                if pair not in indices:
                    indices[pair] = len(pairs)
                    pairs.append(pair)
                option_indices.append(indices[pair])
            row_indices[split].append(option_indices)
    return pairs, row_indices


def _write_npz(path: Path, *, sample_ids: list[str], features: np.ndarray) -> str:
    with path.open("xb") as stream:
        np.savez_compressed(stream, sample_ids=np.asarray(sample_ids), features=features)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256_file(path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    from transformers import AutoModel, AutoTokenizer

    corpus_root = args.corpus_root.resolve(strict=True)
    model_path = args.model_path.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"fresh text feature output required: {output}")
    manifest_path = corpus_root / "manifest.json"
    corpus_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_path = corpus_root / "train.jsonl"
    validation_path = corpus_root / "validation.jsonl"
    if sha256_file(train_path) != corpus_manifest["records"]["train"]["sha256"]:
        raise ValueError("train corpus hash mismatch")
    if sha256_file(validation_path) != corpus_manifest["records"]["validation"]["sha256"]:
        raise ValueError("validation corpus hash mismatch")
    checkpoint = model_path / "pytorch_model.bin"
    if sha256_file(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("BERT-Mini checkpoint hash mismatch")

    train_rows = _read_jsonl(train_path)
    validation_rows = _read_jsonl(validation_path)
    if args.limit_per_split:
        train_rows = train_rows[: args.limit_per_split]
        validation_rows = validation_rows[: args.limit_per_split]
    pairs, row_indices = build_unique_text_pairs(train_rows, validation_rows)

    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False
    )
    model = AutoModel.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=False,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != MODEL_PARAMETERS:
        raise ValueError(f"unexpected BERT-Mini parameter count: {parameter_count}")

    started = time.perf_counter()
    unique_vectors = np.empty((len(pairs), FEATURE_DIMENSION), dtype=np.float32)
    pairs_tokenized_at_max_length = 0
    for start in range(0, len(pairs), args.batch_size):
        batch_pairs = pairs[start : start + args.batch_size]
        encoded = tokenizer(
            [row[0] for row in batch_pairs],
            [row[1] for row in batch_pairs],
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
            return_overflowing_tokens=False,
        )
        if (encoded["attention_mask"].sum(dim=1) == MAX_LENGTH).any():
            pairs_tokenized_at_max_length += int(
                (encoded["attention_mask"].sum(dim=1) == MAX_LENGTH).sum()
            )
        with torch.inference_mode():
            output_values = model(**encoded).last_hidden_state[:, 0, :]
        vectors = output_values.cpu().numpy().astype(np.float32, copy=False)
        if vectors.shape != (len(batch_pairs), FEATURE_DIMENSION) or not np.isfinite(vectors).all():
            raise ValueError("invalid BERT-Mini feature tensor")
        unique_vectors[start : start + len(batch_pairs)] = vectors

    output.mkdir(parents=True)
    split_receipts = {}
    for split, rows in (("train", train_rows), ("validation", validation_rows)):
        features = unique_vectors[np.asarray(row_indices[split], dtype=np.int64)]
        path = output / f"{split}-text-features.npz"
        split_receipts[split] = {
            "sample_count": len(rows),
            "unique_question_option_pairs": int(
                len(set(row_indices[split][i][j] for i in range(len(rows)) for j in range(3)))
            ),
            "feature_shape": list(features.shape),
            "sample_id_order_sha256": hashlib.sha256(
                "\n".join(row["sample_id"] for row in rows).encode("utf-8")
            ).hexdigest(),
            "path": path.name,
            "sha256": _write_npz(
                path, sample_ids=[row["sample_id"] for row in rows], features=features
            ),
        }
    result = {
        "status": "PASS_FROZEN_BERT_MINI_TEXT_FEATURES",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "parameter_count": parameter_count,
        "corpus_manifest_sha256": sha256_file(manifest_path),
        "train_corpus_sha256": corpus_manifest["records"]["train"]["sha256"],
        "validation_corpus_sha256": corpus_manifest["records"]["validation"]["sha256"],
        "text_format": "BERT-Mini [CLS] for question [SEP] option; frozen; max_length=128",
        "pair_count_before_deduplication": 3 * (len(train_rows) + len(validation_rows)),
        "unique_question_option_pair_count": len(pairs),
        "duplicate_pair_encodings_avoided": 3 * (len(train_rows) + len(validation_rows))
        - len(pairs),
        "pairs_tokenized_at_max_length": pairs_tokenized_at_max_length,
        "device": "cpu",
        "threads": args.threads,
        "batch_size": args.batch_size,
        "elapsed_seconds": time.perf_counter() - started,
        "splits": split_receipts,
        "limit_per_split": args.limit_per_split,
    }
    (output / "feature-manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit-per-split", type=int, default=0)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1 or args.limit_per_split < 0:
        parser.error("threads/batch-size must be positive and limit-per-split nonnegative")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
