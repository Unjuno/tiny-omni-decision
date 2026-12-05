"""Measure how well BSD35k-CS labels can be predicted from metadata alone.

This CPU-only diagnostic deliberately uses title, tags, and description as a
shortcut control. It never reads audio and must not be used as a product model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD10K_SHA256,
    )
    from scripts.pretrained_reuse.audit_bsd10k_metadata import (
        METADATA_MEMBER as BSD10K_MEMBER,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_MD5 as BSD35K_MD5,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD35K_SHA256,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        EXPECTED_ROWS as BSD35K_ROWS,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        METADATA_MEMBER as BSD35K_MEMBER,
    )
    from scripts.pretrained_reuse.audit_bsd35kcs_metadata import (
        _read_pinned_csv,
        candidate_train_rows,
        uploader_presence_stratified_folds,
    )
except ModuleNotFoundError:  # Executed directly from this directory.
    from audit_bsd10k_metadata import (  # type: ignore[no-redef]
        EXPECTED_ARCHIVE_SHA256 as BSD10K_SHA256,
    )
    from audit_bsd10k_metadata import (
        METADATA_MEMBER as BSD10K_MEMBER,
    )
    from audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_MD5 as BSD35K_MD5,
    )
    from audit_bsd35kcs_metadata import (
        EXPECTED_ARCHIVE_SHA256 as BSD35K_SHA256,
    )
    from audit_bsd35kcs_metadata import (
        EXPECTED_ROWS as BSD35K_ROWS,
    )
    from audit_bsd35kcs_metadata import (
        METADATA_MEMBER as BSD35K_MEMBER,
    )
    from audit_bsd35kcs_metadata import (
        _read_pinned_csv,
        candidate_train_rows,
        uploader_presence_stratified_folds,
    )

TOKEN_RE = re.compile(r"[\w']+", flags=re.UNICODE)
TEXT_FIELDS = ("title", "tags", "description")


def _tokens(row: dict[str, str]) -> list[str]:
    features: list[str] = []
    for field in TEXT_FIELDS:
        words = TOKEN_RE.findall(row.get(field, "").casefold())
        features.extend(f"{field}:uni:{word}" for word in words)
        features.extend(
            f"{field}:bi:{left}_{right}" for left, right in zip(words, words[1:], strict=False)
        )
    return features


def _probabilities(scores: list[float]) -> list[float]:
    maximum = max(scores)
    values = [math.exp(score - maximum) for score in scores]
    total = sum(values)
    return [value / total for value in values]


def _metrics(
    targets: list[str], predictions: list[list[float]], labels: list[str]
) -> dict[str, Any]:
    if not targets or len(targets) != len(predictions):
        raise ValueError("nonempty aligned targets and predictions are required")
    index = {label: i for i, label in enumerate(labels)}
    correct = [
        max(range(len(labels)), key=row.__getitem__) == index[target]
        for target, row in zip(targets, predictions, strict=True)
    ]
    supports = Counter(targets)
    per_class = {
        label: {
            "n": supports[label],
            "accuracy": (
                sum(ok for target, ok in zip(targets, correct, strict=True) if target == label)
                / supports[label]
            ),
        }
        for label in labels
    }
    nll = -sum(
        math.log(max(row[index[target]], 1e-15))
        for target, row in zip(targets, predictions, strict=True)
    ) / len(targets)
    brier = sum(
        sum((prob - float(label == target)) ** 2 for label, prob in zip(labels, row, strict=True))
        for target, row in zip(targets, predictions, strict=True)
    ) / len(targets)
    confidence = [max(row) for row in predictions]
    ece = 0.0
    for bin_index in range(15):
        members = [
            i
            for i, value in enumerate(confidence)
            if bin_index / 15 <= value < (bin_index + 1) / 15 or (bin_index == 14 and value == 1.0)
        ]
        if members:
            accuracy = sum(correct[i] for i in members) / len(members)
            mean_confidence = sum(confidence[i] for i in members) / len(members)
            ece += len(members) / len(targets) * abs(accuracy - mean_confidence)
    return {
        "n": len(targets),
        "accuracy": sum(correct) / len(correct),
        "macro_accuracy": sum(item["accuracy"] for item in per_class.values()) / len(labels),
        "nll": nll,
        "brier": brier,
        "ece_15": ece,
        "mean_confidence": sum(confidence) / len(confidence),
        "per_class": per_class,
    }


def _uploader_balanced_metrics(
    rows: list[dict[str, str]], predictions: list[list[float]], labels: list[str]
) -> dict[str, Any]:
    """Give each uploader equal weight, then average classes equally."""
    if not rows or len(rows) != len(predictions):
        raise ValueError("nonempty aligned rows and predictions are required")
    label_index = {label: index for index, label in enumerate(labels)}
    groups: dict[str, list[tuple[str, float, float, float]]] = defaultdict(list)
    for row, probabilities in zip(rows, predictions, strict=True):
        target = row["class"]
        predicted = max(range(len(labels)), key=probabilities.__getitem__)
        correct = float(predicted == label_index[target])
        nll = -math.log(max(probabilities[label_index[target]], 1e-15))
        brier = sum(
            (probability - float(label == target)) ** 2
            for label, probability in zip(labels, probabilities, strict=True)
        )
        groups[row["uploader"].strip().casefold()].append((target, correct, nll, brier))

    def average(values: list[float]) -> float:
        return sum(values) / len(values)

    per_uploader = []
    per_class_values: dict[str, dict[str, list[float]]] = {
        label: {"accuracy": [], "nll": [], "brier": []} for label in labels
    }
    for group_rows in groups.values():
        per_uploader.append(
            {
                metric: average([row[index] for row in group_rows])
                for metric, index in (("accuracy", 1), ("nll", 2), ("brier", 3))
            }
        )
        by_class: dict[str, list[tuple[str, float, float, float]]] = defaultdict(list)
        for row in group_rows:
            by_class[row[0]].append(row)
        for label, class_rows in by_class.items():
            for metric, index in (("accuracy", 1), ("nll", 2), ("brier", 3)):
                per_class_values[label][metric].append(average([row[index] for row in class_rows]))

    per_class = {
        label: {metric: average(values) for metric, values in metric_values.items()}
        for label, metric_values in per_class_values.items()
    }
    return {
        "unique_uploaders": len(per_uploader),
        "uploader_macro_accuracy": average([row["accuracy"] for row in per_uploader]),
        "uploader_macro_nll": average([row["nll"] for row in per_uploader]),
        "uploader_macro_brier": average([row["brier"] for row in per_uploader]),
        "class_uploader_macro_accuracy": average([row["accuracy"] for row in per_class.values()]),
        "class_uploader_macro_nll": average([row["nll"] for row in per_class.values()]),
        "class_uploader_macro_brier": average([row["brier"] for row in per_class.values()]),
        "per_class": per_class,
    }


def _fit_fold(
    train_rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    labels: list[str],
    *,
    alpha: float = 1.0,
) -> tuple[list[list[float]], list[str], list[float]]:
    if alpha <= 0 or not train_rows or not validation_rows:
        raise ValueError("positive smoothing and nonempty train/validation rows are required")
    class_tokens: dict[str, Counter[str]] = {label: Counter() for label in labels}
    class_totals = Counter()
    class_documents = Counter()
    vocabulary: set[str] = set()
    for row in train_rows:
        label = row["class"]
        tokens = _tokens(row)
        class_tokens[label].update(tokens)
        class_totals[label] += len(tokens)
        class_documents[label] += 1
        vocabulary.update(tokens)
    if set(class_documents) != set(labels):
        raise ValueError("every class must appear in each training fold")
    vocabulary_size = len(vocabulary)
    document_count = len(train_rows)
    log_priors = {label: math.log(class_documents[label] / document_count) for label in labels}
    log_denominators = {
        label: math.log(class_totals[label] + alpha * max(vocabulary_size, 1)) for label in labels
    }
    predictions: list[list[float]] = []
    majority = min(labels, key=lambda label: (-class_documents[label], label))
    majority_predictions: list[str] = []
    priors = [class_documents[label] / document_count for label in labels]
    for row in validation_rows:
        counts = Counter(_tokens(row))
        scores = []
        for label in labels:
            score = log_priors[label]
            denominator = log_denominators[label]
            token_counts = class_tokens[label]
            score += sum(
                count * (math.log(token_counts[token] + alpha) - denominator)
                for token, count in counts.items()
            )
            scores.append(score)
        predictions.append(_probabilities(scores))
        majority_predictions.append(majority)
    return predictions, majority_predictions, priors


def audit_metadata_shortcut(rows: list[dict[str, str]], *, seed: int = 17) -> dict[str, Any]:
    """Run fixed multinomial Naive Bayes in five uploader-grouped folds."""
    if not rows:
        raise ValueError("candidate rows are required")
    labels = sorted({row["class"] for row in rows})
    folds = uploader_presence_stratified_folds(rows, seed=seed, fold_count=5)
    by_fold: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_fold[folds[row["uploader"].strip().casefold()]].append(row)

    all_targets: list[str] = []
    all_rows: list[dict[str, str]] = []
    all_predictions: list[list[float]] = []
    all_majority_accuracy_count = 0
    all_prior_predictions: list[list[float]] = []
    out_of_fold_predictions: list[dict[str, Any]] = []
    split_digest = hashlib.sha256()
    fold_results = []
    for fold in range(5):
        validation = by_fold[fold]
        train = [
            row for other_fold in range(5) if other_fold != fold for row in by_fold[other_fold]
        ]
        predicted, majority_labels, priors = _fit_fold(train, validation, labels)
        targets = [row["class"] for row in validation]
        fold_metrics = _metrics(targets, predicted, labels)
        fold_metrics["fold"] = fold
        fold_metrics["label_only_majority_accuracy"] = sum(
            target == majority for target, majority in zip(targets, majority_labels, strict=True)
        ) / len(targets)
        fold_metrics["train_uploader_groups"] = len({row["uploader"] for row in train})
        fold_metrics["validation_uploader_groups"] = len({row["uploader"] for row in validation})
        fold_results.append(fold_metrics)
        for row, probabilities in zip(validation, predicted, strict=True):
            predicted_index = max(range(len(labels)), key=probabilities.__getitem__)
            out_of_fold_predictions.append(
                {
                    "sound_id": row["sound_id"],
                    "target": row["class"],
                    "prediction": labels[predicted_index],
                    "confidence": probabilities[predicted_index],
                    "fold": fold,
                }
            )
            split_digest.update(f"{row['sound_id']}\t{fold}\n".encode())
        all_targets.extend(targets)
        all_rows.extend(validation)
        all_predictions.extend(predicted)
        all_majority_accuracy_count += sum(
            target == majority for target, majority in zip(targets, majority_labels, strict=True)
        )
        all_prior_predictions.extend([priors] * len(targets))
    result = _metrics(all_targets, all_predictions, labels)
    prior_metrics = _metrics(all_targets, all_prior_predictions, labels)
    group_balanced = _uploader_balanced_metrics(all_rows, all_predictions, labels)
    prior_group_balanced = _uploader_balanced_metrics(all_rows, all_prior_predictions, labels)
    return {
        "schema_version": 1,
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "fold_count": 5,
        "split_group": "uploader",
        "candidate_rows": len(rows),
        "candidate_sound_ids_sha256": hashlib.sha256(
            "\n".join(sorted(row["sound_id"] for row in rows)).encode()
        ).hexdigest(),
        "out_of_fold_assignment_sha256": split_digest.hexdigest(),
        "unique_uploaders": len({row["uploader"] for row in rows}),
        "class_count": len(labels),
        "labels": labels,
        "metadata_fields_used": list(TEXT_FIELDS),
        "metadata_fields_excluded": [
            "sound_id",
            "class_idx",
            "class_top",
            "confidence",
            "uploader",
            "license",
        ],
        "features": (
            "casefolded Unicode word unigrams and adjacent bigrams; "
            "multinomial Naive Bayes; alpha=1"
        ),
        "fold_metrics": fold_results,
        "out_of_fold_predictions": out_of_fold_predictions,
        "out_of_fold_metadata_only_metrics": result,
        "out_of_fold_metadata_only_uploader_balanced_metrics": group_balanced,
        "out_of_fold_label_only_prior_metrics": prior_metrics,
        "out_of_fold_label_only_prior_uploader_balanced_metrics": prior_group_balanced,
        "out_of_fold_label_only_majority_accuracy": (
            all_majority_accuracy_count / len(all_targets)
        ),
        "uniform_chance_accuracy": 1 / len(labels),
        "interpretation": (
            "shortcut diagnostic only; not a product model, audio baseline, "
            "or model-selection result"
        ),
        "audio_accessed": False,
        "evaluation_or_sealed_data_accessed": False,
        "gpu_used": False,
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def load_candidates(
    bsd35k_zip: Path, bsd10k_zip: Path
) -> tuple[list[dict[str, str]], dict[str, str]]:
    rows35, source35 = _read_pinned_csv(
        bsd35k_zip, BSD35K_MEMBER, BSD35K_SHA256, BSD35K_MD5, BSD35K_ROWS
    )
    rows10, source10 = _read_pinned_csv(
        bsd10k_zip,
        BSD10K_MEMBER,
        BSD10K_SHA256,
        "4c62c705fc39b83cd351098ab314274c",
        10_956,
    )
    rows = candidate_train_rows(rows35, rows10, seed=17)
    return rows, {
        "bsd35k_metadata_sha256": source35["sha256"],
        "bsd10k_metadata_sha256": source10["sha256"],
        "candidate_sound_ids_sha256": hashlib.sha256(
            "\n".join(sorted(row["sound_id"] for row in rows)).encode()
        ).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bsd35k_metadata_zip", type=Path)
    parser.add_argument("bsd10k_metadata_zip", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows, source = load_candidates(args.bsd35k_metadata_zip, args.bsd10k_metadata_zip)
    result = audit_metadata_shortcut(rows)
    result["source_hashes"] = source
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=False)
    args.output.write_text(payload, encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "candidate_rows",
                    "unique_uploaders",
                    "class_count",
                    "out_of_fold_metadata_only_metrics",
                    "out_of_fold_label_only_prior_metrics",
                    "out_of_fold_label_only_majority_accuracy",
                    "source_hashes",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
