"""Read-only data-quality audit for a frozen LibriSpeech train360 Path A run."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SOURCE_TRAINING_CODE_COMMIT = "66092569554b3b045e2e3afd0446e5e4e2c33cd7"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text: str) -> str:
    return " ".join(text.upper().split())


def _expected_accuracy(values: list[int], target: int, rule: str) -> float:
    if rule == "shortest":
        selected = [index for index, value in enumerate(values) if value == min(values)]
    elif rule == "longest":
        selected = [index for index, value in enumerate(values) if value == max(values)]
    else:
        median = statistics.median(values)
        distances = [abs(value - median) for value in values]
        selected = [index for index, value in enumerate(distances) if value == min(distances)]
    return 1.0 / len(selected) if target in selected else 0.0


def _midrank(values: list[int], target: int) -> float:
    below = sum(value < values[target] for value in values)
    tied = sum(value == values[target] for value in values)
    return 1.0 + below + (tied - 1) / 2.0


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]


def condition_metrics(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    if not rows:
        raise ValueError(f"{condition} rows must not be empty")
    positions: Counter[int] = Counter()
    heuristic_scores: dict[str, dict[str, list[float]]] = {
        unit: {rule: [] for rule in ("shortest", "longest", "closest_median")}
        for unit in ("words", "characters")
    }
    target_ranks: dict[str, list[float]] = {"words": [], "characters": []}
    text_rows: dict[str, set[int]] = defaultdict(set)
    speaker_rows: dict[str, list[int]] = defaultdict(list)
    chapter_ids: set[str] = set()
    asset_ids: set[str] = set()
    target_id_by_text: dict[str, str] = {}

    for row_index, row in enumerate(rows):
        options = row["options_by_condition"][condition]
        target_index = int(row["target_index"])
        normalized_options = [normalize(value) for value in options]
        target = normalize(row["target_text"])
        if len(options) != 4 or len(set(normalized_options)) != 4:
            raise ValueError(f"{condition} row {row['sample_id']} needs four unique options")
        if target_index not in range(4) or normalized_options[target_index] != target:
            raise ValueError(f"{condition} target position mismatch in {row['sample_id']}")
        positions[target_index] += 1
        prior_id = target_id_by_text.setdefault(target, str(row["sample_id"]))
        if prior_id != str(row["sample_id"]):
            raise ValueError(f"duplicate normalized target transcript {target!r}")
        speaker_rows[str(row["speaker_id"])].append(row_index)
        chapter_ids.add(str(row["chapter_id"]))
        asset_ids.add(str(row["media_sha256"]))
        for option in set(normalized_options):
            text_rows[option].add(row_index)

        counts = {
            "words": [len(value.split()) for value in normalized_options],
            "characters": [len(value.replace(" ", "")) for value in normalized_options],
        }
        for unit, values in counts.items():
            target_ranks[unit].append(_midrank(values, target_index))
            for rule in heuristic_scores[unit]:
                heuristic_scores[unit][rule].append(
                    _expected_accuracy(values, target_index, rule)
                )

    union_find = _UnionFind(len(rows))
    for indices in speaker_rows.values():
        for index in indices[1:]:
            union_find.union(indices[0], index)
    for indices in text_rows.values():
        ordered_indices = sorted(indices)
        for index in ordered_indices[1:]:
            union_find.union(ordered_indices[0], index)
    component_sizes = Counter(union_find.find(index) for index in range(len(rows)))
    donor_rows: dict[str, set[int]] = defaultdict(set)
    distractor_mentions = mapped_distractor_mentions = 0
    unmapped_distractor_texts: set[str] = set()
    for row_index, row in enumerate(rows):
        options = row["options_by_condition"][condition]
        target_index = int(row["target_index"])
        for option_index, option in enumerate(options):
            if option_index == target_index:
                continue
            distractor_mentions += 1
            donor_id = target_id_by_text.get(normalize(option))
            if donor_id is None:
                unmapped_distractor_texts.add(normalize(option))
                continue
            mapped_distractor_mentions += 1
            donor_rows[donor_id].add(row_index)
    donor_union_find = _UnionFind(len(rows))
    for indices in speaker_rows.values():
        for index in indices[1:]:
            donor_union_find.union(indices[0], index)
    for indices in donor_rows.values():
        ordered_indices = sorted(indices)
        for index in ordered_indices[1:]:
            donor_union_find.union(ordered_indices[0], index)
    donor_component_sizes = Counter(
        donor_union_find.find(index) for index in range(len(rows))
    )
    count = len(rows)
    return {
        "count": count,
        "target_position_counts_0_to_3": [positions[index] for index in range(4)],
        "majority_position_baseline_accuracy": max(positions.values()) / count,
        "unique_speakers": len(speaker_rows),
        "unique_chapters": len(chapter_ids),
        "unique_target_audio_assets": len(asset_ids),
        "unique_target_transcripts": len(target_id_by_text),
        "length_heuristics_expected_accuracy": {
            unit: {
                rule: sum(scores) / count for rule, scores in rules.items()
            }
            for unit, rules in heuristic_scores.items()
        },
        "target_length_midranks_1_to_4": {
            unit: {
                "mean": sum(values) / count,
                "median": statistics.median(values),
            }
            for unit, values in target_ranks.items()
        },
        "candidate_text_reuse": {
            "unique_option_texts": len(text_rows),
            "texts_appearing_in_multiple_rows": sum(len(v) > 1 for v in text_rows.values()),
            "maximum_rows_sharing_one_option_text": max(map(len, text_rows.values())),
            "speaker_or_option_text_dependency_components": len(component_sizes),
            "largest_speaker_or_option_text_component": max(component_sizes.values()),
        },
        "source_id_reuse_reconstructed_from_unique_target_texts": {
            "distractor_option_mentions": distractor_mentions,
            "distractor_mentions_mapped_to_target_sample_ids": mapped_distractor_mentions,
            "distractor_mentions_without_target_row_mapping": (
                distractor_mentions - mapped_distractor_mentions
            ),
            "unique_unmapped_distractor_texts": len(unmapped_distractor_texts),
            "unique_mapped_distractor_sample_ids": len(donor_rows),
            "mapped_distractor_sample_ids_reused_across_rows": sum(
                len(indices) > 1 for indices in donor_rows.values()
            ),
            "maximum_rows_reusing_one_mapped_distractor_sample": max(
                (len(indices) for indices in donor_rows.values()), default=0
            ),
            "speaker_or_mapped_donor_id_components": len(donor_component_sizes),
            "largest_speaker_or_mapped_donor_id_component": max(
                donor_component_sizes.values()
            ),
            "mapping_note": (
                "A distractor text is mapped to its sample_id only when the same normalized "
                "text appears as a unique target in this split. Unmapped text belongs to an "
                "unrepresented candidate source or otherwise lacks a checked identity."
            ),
        },
        "dependency_component_note": (
            "Conservative dependence proxy: rows are connected by shared speaker or any shared "
            "normalized candidate text; components are not asserted to be statistical clusters."
        ),
    }


def _read_prediction_ids(path: Path) -> dict[str, int]:
    result: dict[str, int] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row.get("sample_id")
            target_index = row.get("target_index")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"{path}:{line_number} has no sample_id")
            if not isinstance(target_index, int) or target_index not in range(4):
                raise ValueError(f"{path}:{line_number} has invalid target_index")
            if sample_id in result:
                raise ValueError(f"{path}:{line_number} repeats sample {sample_id}")
            result[sample_id] = target_index
    return result


def _load_split(path: Path, *, keep_options: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            sample_id = raw.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                raise ValueError(f"{path}:{line_number} has an invalid or duplicate sample_id")
            seen.add(sample_id)
            row = {
                "sample_id": sample_id,
                "speaker_id": str(raw["speaker_id"]),
                "chapter_id": str(raw["chapter_id"]),
                "target_text": str(raw["target_text"]),
                "target_index": int(raw["target_index"]),
                "media_sha256": str(raw["media_sha256"]),
            }
            if keep_options:
                row["options_by_condition"] = raw["options_by_condition"]
                if "choice_sample_ids_by_condition" in raw:
                    row["choice_sample_ids_by_condition"] = raw[
                        "choice_sample_ids_by_condition"
                    ]
            rows.append(row)
    return rows


def _overlap_summary(
    train: list[dict[str, Any]], validation: list[dict[str, Any]]
) -> dict[str, int]:
    fields = {
        "sample_id": lambda row: str(row["sample_id"]),
        "speaker_id": lambda row: str(row["speaker_id"]),
        "normalized_target_text": lambda row: normalize(row["target_text"]),
        "media_sha256": lambda row: str(row["media_sha256"]),
    }
    result = {}
    for name, key in fields.items():
        left = {key(row) for row in train}
        right = {key(row) for row in validation}
        result[name] = len(left & right)
    return result


def cross_split_option_metrics(
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    condition: str,
) -> dict[str, int | str]:
    """Measure candidate text and, when present, candidate source overlap across splits."""
    train_targets = {normalize(str(row["target_text"])) for row in train}
    validation_targets = {normalize(str(row["target_text"])) for row in validation}
    train_target_ids = {str(row["sample_id"]) for row in train}
    validation_target_ids = {str(row["sample_id"]) for row in validation}
    train_options: Counter[str] = Counter()
    validation_options: Counter[str] = Counter()
    train_distractors: Counter[str] = Counter()
    validation_distractors: Counter[str] = Counter()
    train_source_ids: Counter[str] = Counter()
    validation_source_ids: Counter[str] = Counter()
    train_distractor_source_ids: Counter[str] = Counter()
    validation_distractor_source_ids: Counter[str] = Counter()
    source_id_rows = 0
    source_id_rows_by_split = {"train": 0, "validation": 0}
    expected_rows = len(train) + len(validation)
    for rows, options_counter, distractor_counter in (
        (train, train_options, train_distractors),
        (validation, validation_options, validation_distractors),
    ):
        for row in rows:
            options = row["options_by_condition"][condition]
            target_index = int(row["target_index"])
            if len(options) != 4 or target_index not in range(4):
                raise ValueError(f"{condition} row {row['sample_id']} has an invalid choice set")
            source_ids_by_condition = row.get("choice_sample_ids_by_condition")
            source_ids = (
                source_ids_by_condition.get(condition)
                if isinstance(source_ids_by_condition, dict)
                else None
            )
            if source_ids is not None:
                if (
                    not isinstance(source_ids, list)
                    or len(source_ids) != 4
                    or any(not isinstance(value, str) or not value for value in source_ids)
                    or len(set(source_ids)) != 4
                ):
                    raise ValueError(
                        f"{condition} row {row['sample_id']} has invalid choice source IDs"
                    )
                if source_ids[target_index] != str(row["sample_id"]):
                    raise ValueError(
                        f"{condition} row {row['sample_id']} target source ID mismatch"
                    )
                source_id_rows += 1
                split_name = "train" if rows is train else "validation"
                source_id_rows_by_split[split_name] += 1
            for index, option in enumerate(options):
                text = normalize(str(option))
                options_counter[text] += 1
                if source_ids is not None:
                    source_counter = (
                        train_source_ids if rows is train else validation_source_ids
                    )
                    source_counter[source_ids[index]] += 1
                if index != target_index:
                    distractor_counter[text] += 1
                    if source_ids is not None:
                        source_counter = (
                            train_distractor_source_ids
                            if rows is train
                            else validation_distractor_source_ids
                        )
                        source_counter[source_ids[index]] += 1

    shared_option_texts = set(train_options) & set(validation_options)
    validation_donors = set(validation_distractors) & train_targets
    train_donors = set(train_distractors) & validation_targets
    result = {
        "unique_option_texts_shared_across_splits": len(shared_option_texts),
        "train_option_mentions_with_text_seen_in_validation": sum(
            count for text, count in train_options.items() if text in validation_options
        ),
        "validation_option_mentions_with_text_seen_in_train": sum(
            count
            for text, count in validation_options.items()
            if text in train_options
        ),
        "validation_distractor_mentions_matching_train_target_transcripts": sum(
            validation_distractors[text] for text in validation_donors
        ),
        "unique_validation_distractors_matching_train_targets": len(validation_donors),
        "train_distractor_mentions_matching_validation_target_transcripts": sum(
            train_distractors[text] for text in train_donors
        ),
        "unique_train_distractors_matching_validation_targets": len(train_donors),
        "choice_source_id_rows_with_complete_metadata": source_id_rows,
        "choice_source_id_rows_expected": expected_rows,
        "train_choice_source_id_rows_with_complete_metadata": source_id_rows_by_split[
            "train"
        ],
        "validation_choice_source_id_rows_with_complete_metadata": source_id_rows_by_split[
            "validation"
        ],
    }
    if source_id_rows == expected_rows:
        validation_source_donors = set(validation_distractor_source_ids) & train_target_ids
        train_source_donors = set(train_distractor_source_ids) & validation_target_ids
        result.update(
            {
                "choice_source_id_audit_status": "complete",
                "unique_choice_source_ids_shared_across_splits": len(
                    set(train_source_ids) & set(validation_source_ids)
                ),
                "validation_distractor_mentions_matching_train_target_source_ids": sum(
                    validation_distractor_source_ids[source_id]
                    for source_id in validation_source_donors
                ),
                "unique_validation_distractors_matching_train_target_source_ids": len(
                    validation_source_donors
                ),
                "train_distractor_mentions_matching_validation_target_source_ids": sum(
                    train_distractor_source_ids[source_id]
                    for source_id in train_source_donors
                ),
                "unique_train_distractors_matching_validation_target_source_ids": len(
                    train_source_donors
                ),
            }
        )
    else:
        result["choice_source_id_audit_status"] = "incomplete_or_unavailable"
    return result


def audit(dataset_dir: Path, training_dir: Path) -> dict[str, Any]:
    train_path = dataset_dir / "train.jsonl"
    validation_path = dataset_dir / "validation.jsonl"
    manifest_path = dataset_dir / "dataset-manifest.json"
    hard_predictions_path = training_dir / "ensemble-best-hard-predictions.jsonl"
    random_predictions_path = training_dir / "ensemble-best-random-predictions.jsonl"
    training_report_path = training_dir / "run-report.json"
    effective_config_path = training_dir / "effective-config.json"
    repository_root = Path(__file__).resolve().parents[1]
    source_result_manifest = (
        repository_root
        / "manifests"
        / "pretrained_reuse"
        / "librispeech_train360_path_a_result_20261204.json"
    )

    train = _load_split(train_path, keep_options=True)
    validation = _load_split(validation_path, keep_options=True)
    hard_ids = _read_prediction_ids(hard_predictions_path)
    random_ids = _read_prediction_ids(random_predictions_path)
    if hard_ids != random_ids:
        raise ValueError("saved hard/random predictions do not share identical IDs and targets")
    validation_by_id = {row["sample_id"]: row for row in validation}
    if not set(hard_ids).issubset(validation_by_id):
        raise ValueError("saved validation predictions include an ID outside validation.jsonl")
    effective_validation = []
    for sample_id, target_index in hard_ids.items():
        row = validation_by_id[sample_id]
        if int(row["target_index"]) != target_index:
            raise ValueError(f"saved target index differs for validation sample {sample_id}")
        effective_validation.append(row)
    effective_validation.sort(key=lambda row: row["sample_id"])

    raw_position_counts = Counter(int(row["target_index"]) for row in validation)
    train_position_counts = Counter(int(row["target_index"]) for row in train)
    return {
        "schema_version": 1,
        "audit_id": "librispeech-train360-data-integrity-20261205",
        "scope": (
            "read-only data audit of the already exposed train/validation splits; no training, "
            "new model evaluation, sealed-audit data, audio payload, or GPU use"
        ),
        "source_training_code_commit": SOURCE_TRAINING_CODE_COMMIT,
        "audit_code_sha256": sha256_file(Path(__file__).resolve()),
        "inputs": {
            "dataset_dir": str(dataset_dir.resolve()),
            "training_dir": str(training_dir.resolve()),
            "dataset_manifest_sha256": sha256_file(manifest_path),
            "train_jsonl_sha256": sha256_file(train_path),
            "validation_jsonl_sha256": sha256_file(validation_path),
            "hard_validation_prediction_ids_sha256": sha256_file(hard_predictions_path),
            "random_validation_prediction_ids_sha256": sha256_file(random_predictions_path),
            "training_run_report_sha256": sha256_file(training_report_path),
            "effective_config_sha256": sha256_file(effective_config_path),
            "source_result_manifest_sha256": sha256_file(source_result_manifest),
        },
        "split_integrity": {
            "train_rows": len(train),
            "validation_rows_raw": len(validation),
            "validation_rows_used_by_saved_run": len(effective_validation),
            "train_target_position_counts_0_to_3": [
                train_position_counts[index] for index in range(4)
            ],
            "validation_target_position_counts_raw_0_to_3": [
                raw_position_counts[index] for index in range(4)
            ],
            "hard_random_saved_evaluation_ids_and_targets_identical": True,
            "cross_split_overlap_counts": _overlap_summary(train, validation),
            "cross_split_candidate_text_overlap": {
                condition: cross_split_option_metrics(train, validation, condition)
                for condition in ("hard", "random")
            },
        },
        "validation_data_diagnostics": {
            "raw_split": {
                condition: condition_metrics(validation, condition)
                for condition in ("hard", "random")
            },
            "exact_saved_evaluation_ids": {
                condition: condition_metrics(effective_validation, condition)
                for condition in ("hard", "random")
            },
        },
        "limitations": [
            "Validation was used for model selection; derived metrics are development-only.",
            "Length and option-position are diagnostics, not tuning criteria.",
            "Text-based dependency components are a conservative proxy, not proof of independence.",
            "No sealed-audit transcripts, media, labels, or predictions were read.",
            "No audio files, checkpoints, model weights, or GPU were loaded.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {args.output}")
    result = audit(args.dataset_dir, args.training_dir)
    result["output_path"] = str(args.output.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
