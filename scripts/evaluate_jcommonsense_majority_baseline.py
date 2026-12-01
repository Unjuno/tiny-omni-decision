"""Evaluate a train-prior majority baseline on a frozen train-only split."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from scripts.audit_jcommonsense_morality_data import Example, load_split, sha256


def classification_metrics(
    probabilities: list[list[float]], targets: list[int], n_bins: int = 15
) -> dict[str, float]:
    predictions = [max(range(len(row)), key=row.__getitem__) for row in probabilities]
    accuracy = (
        sum(pred == target for pred, target in zip(predictions, targets, strict=True))
        / len(targets)
    )
    nll = -sum(
        math.log(max(row[target], 1e-12))
        for row, target in zip(probabilities, targets, strict=True)
    ) / len(targets)
    brier = sum(
        sum((prob - float(index == target)) ** 2 for index, prob in enumerate(row))
        for row, target in zip(probabilities, targets, strict=True)
    ) / len(targets)
    bins: list[list[float]] = [[] for _ in range(n_bins)]
    for row, target, prediction in zip(probabilities, targets, predictions, strict=True):
        confidence = row[prediction]
        bins[min(int(confidence * n_bins), n_bins - 1)].append(
            float(prediction == target) - confidence
        )
    ece = sum(
        len(bucket) * abs(sum(bucket) / len(bucket)) for bucket in bins if bucket
    ) / len(targets)
    return {"accuracy": accuracy, "nll": nll, "brier": brier, "ece_15": ece}


def evaluate_majority(
    examples: list[Example], split: dict[str, object]
) -> dict[str, object]:
    train_indices = split["train_indices"]
    validation_indices = split["validation_indices"]
    if not isinstance(train_indices, list) or not isinstance(validation_indices, list):
        raise ValueError("split must contain train_indices and validation_indices lists")
    if split.get("source_train_sha256") == "":
        raise ValueError("split manifest is missing source_train_sha256")
    if len(set(train_indices + validation_indices)) != len(examples):
        raise ValueError("split indices do not partition every source row exactly once")
    if set(train_indices) & set(validation_indices):
        raise ValueError("train and validation indices overlap")
    if sorted(train_indices + validation_indices) != list(range(len(examples))):
        raise ValueError("split indices are outside the source dataset")

    train_counts = Counter(int(examples[index]["label"]) for index in train_indices)
    if set(train_counts) != {0, 1}:
        raise ValueError("both labels are required in the training partition")
    total = sum(train_counts.values())
    probabilities = [train_counts[0] / total, train_counts[1] / total]
    targets = [int(examples[index]["label"]) for index in validation_indices]
    rows = [probabilities[:] for _ in targets]
    prediction = max(range(2), key=probabilities.__getitem__)
    return {
        "rule": "predict training majority class; output training class frequencies",
        "training_label_counts": dict(sorted(train_counts.items())),
        "validation_label_counts": dict(sorted(Counter(targets).items())),
        "predicted_class": prediction,
        "probabilities_class_0_then_1": probabilities,
        "metrics": classification_metrics(rows, targets),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    source_hash = sha256(args.train)
    if split.get("source_train_sha256") != source_hash:
        raise ValueError("split manifest belongs to a different train CSV")
    examples = load_split(args.train)
    result = {
        "source_train_sha256": source_hash,
        "split_seed": split["seed"],
        "train_index_sha256": split["train_index_sha256"],
        "validation_index_sha256": split["validation_index_sha256"],
        "official_dev_used": False,
        "official_test_used": False,
        "baseline": evaluate_majority(examples, split),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
