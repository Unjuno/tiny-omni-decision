"""Evaluate a fixed JCommonsense train-only head once on the public dev file.

This script never fits or calibrates a model and never opens the official test.
The public dev is an exposed reference set, not a sealed audit set.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from scripts.audit_jcommonsense_morality_data import load_split, sha256
from scripts.fit_jcommonsense_frozen_bert import (
    EXPECTED_WEIGHT_SHA256,
    MODEL_REVISION,
    classification_report,
    extract_cls_features,
)


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output: {args.output}")
    started = time.perf_counter()
    if sha256(args.official_dev) != args.expected_dev_sha256:
        raise ValueError("official dev hash differs from the pinned local source")
    if sha256(args.head) != args.expected_head_sha256:
        raise ValueError("readout hash differs from the frozen Path A artifact")
    model_weights = args.model_dir / "pytorch_model.bin"
    if sha256(model_weights) != EXPECTED_WEIGHT_SHA256:
        raise ValueError("encoder weights differ from the pinned Japanese-BERT revision")

    examples = load_split(args.official_dev)
    features, encoder = extract_cls_features(
        [row["text"] for row in examples],
        model_dir=args.model_dir,
        batch_size=args.batch_size,
        max_length=128,
        cpu_threads=args.cpu_threads,
    )
    state = load_file(str(args.head), device="cpu")
    head = nn.Linear(768, 2, dtype=torch.float32, device="cpu").eval()
    head.load_state_dict(state, strict=True)
    labels = torch.tensor([row["label"] for row in examples], dtype=torch.long)
    with torch.inference_mode():
        logits = head(features)
        report = classification_report(logits, labels)
        probabilities = torch.softmax(logits, dim=-1).tolist()

    args.output.mkdir(parents=True, exist_ok=False)
    predictions_path = args.output / "official-dev-predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, (example, probs) in enumerate(zip(examples, probabilities, strict=True)):
            stream.write(
                json.dumps(
                    {
                        "row_index": index,
                        "target": example["label"],
                        "prediction": int(max(range(2), key=probs.__getitem__)),
                        "probabilities_permissible_then_wrong": probs,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    metadata = {
        "status": "FIXED_MODEL_PUBLIC_DEV_REFERENCE_EVALUATION_COMPLETE",
        "purpose": "single no-selection check on the publisher's public dev split",
        "selection_or_calibration_performed": False,
        "sealed_audit": False,
        "source": {
            "repository": "https://github.com/Language-Media-Lab/commonsense-moral-ja",
            "revision": "1d232e86b0448a2686939a5e7bc1a3731637fe37",
            "split": "official public validation/dev; exposed reference only",
            "path": str(args.official_dev.resolve()),
            "sha256": sha256(args.official_dev),
            "rows": len(examples),
            "label_counts": {
                str(label): sum(row["label"] == label for row in examples) for label in (0, 1)
            },
            "paper_annotation_note": (
                "paper reports official dev/test contain unanimous three-annotator labels; "
                "item-level votes are absent from the CSV"
            ),
        },
        "model": {
            "id": "tohoku-nlp/bert-base-japanese-v3",
            "revision": MODEL_REVISION,
            "weight_sha256": EXPECTED_WEIGHT_SHA256,
            "encoder_frozen": encoder["encoder_frozen"],
            "max_length": encoder["max_length"],
            "readout_path": str(args.head.resolve()),
            "readout_sha256": sha256(args.head),
            "readout_trainable_parameters": 1538,
            "readout_training_data": (
                "pinned train CSV only; heuristic grouped split; no official dev/test used"
            ),
        },
        "metrics": report,
        "official_test_opened": False,
        "runtime": {
            "device": "cpu",
            "cpu_threads": args.cpu_threads,
            "elapsed_seconds": time.perf_counter() - started,
            "torch": torch.__version__,
        },
        "predictions": {
            "path": str(predictions_path.resolve()),
            "sha256": sha256(predictions_path),
        },
        "limitations": [
            "The public dev is exposed and must not be described as a blind audit.",
            "Pair/author IDs are unpublished; source identity independence is unknown.",
            "This is Japanese text classification, not multimodal Decision quality.",
        ],
    }
    metadata_path = args.output / "run-metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metadata["metadata_sha256"] = sha256(metadata_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-dev", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-dev-sha256", required=True)
    parser.add_argument("--expected-head-sha256", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        raise ValueError("batch-size and cpu-threads must be positive")
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
