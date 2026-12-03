"""Build a separately versioned exact-word-count LibriSpeech choice condition."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tiny_omni_decision.audio_hard_negatives import (
    TranscriptRecord,
    make_transcript_record,
    normalize_transcript,
    parse_cmudict,
    vocabulary_jaccard,
)

TRAIN_SHA256 = "a4d171d36237b44972361ccb0985889a98ddab47731173ddf2aca7ee3559e78c"
VALIDATION_SHA256 = "df2d590b97af91a847f0982c20d1e88a449d289327678f632504db560bcfb6ed"
CMUDICT_SHA256 = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
CMUDICT_LICENSE_SHA256 = "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a"
SEED = 17


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _validate_split_identity(train: list[dict[str, Any]], validation: list[dict[str, Any]]) -> None:
    split_ids = []
    for name, rows in (("train", train), ("validation", validation)):
        ids = [row.get("sample_id") for row in rows]
        if not rows or any(not isinstance(value, str) for value in ids):
            raise ValueError(f"{name} examples must be nonempty and have string IDs")
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name} contains duplicate sample IDs")
        split_ids.append(set(ids))
        for row in rows:
            if row.get("speaker_id") is None or row.get("chapter_id") is None:
                raise ValueError(f"{name} example lacks speaker/chapter grouping")
    if split_ids[0] & split_ids[1]:
        raise ValueError("train/validation sample IDs overlap")
    train_chapters = {(str(row["speaker_id"]), str(row["chapter_id"])) for row in train}
    validation_chapters = {(str(row["speaker_id"]), str(row["chapter_id"])) for row in validation}
    if train_chapters & validation_chapters:
        raise ValueError("train/validation speaker-chapter groups overlap")
    left_speakers = {str(row["speaker_id"]) for row in train}
    right_speakers = {str(row["speaker_id"]) for row in validation}
    if left_speakers & right_speakers:
        raise ValueError("train/validation speaker identity overlap")
    left_text = {normalize_transcript(str(row["target_text"])) for row in train}
    right_text = {normalize_transcript(str(row["target_text"])) for row in validation}
    if left_text & right_text:
        raise ValueError("train/validation normalized target text overlap")


def _choice_order(sample_id: str, distractor_ids: list[str], target_index: int) -> list[str]:
    ordered = sorted(
        distractor_ids,
        key=lambda value: hashlib.sha256(f"{SEED}:{sample_id}:{value}".encode()).hexdigest(),
    )
    choices: list[str | None] = [None, None, None, None]
    choices[target_index] = "__TARGET__"
    iterator = iter(ordered)
    for index in range(4):
        if index != target_index:
            choices[index] = next(iterator)
    return [str(value) for value in choices]


def _cheap_phoneme_rank(
    target: TranscriptRecord,
    candidate: TranscriptRecord,
    bigrams_by_id: dict[str, Counter[tuple[str, str]]],
    bigram_totals: dict[str, int],
    character_counts: dict[str, int],
) -> tuple[float, float, float, str]:
    target_bigrams = bigrams_by_id[target.sample_id]
    candidate_bigrams = bigrams_by_id[candidate.sample_id]
    denominator = bigram_totals[target.sample_id] + bigram_totals[candidate.sample_id]
    overlap = sum(
        min(target_bigrams[token], candidate_bigrams[token])
        for token in target_bigrams.keys() & candidate_bigrams.keys()
    )
    dice = 2.0 * overlap / denominator if denominator else 0.0
    lexical = vocabulary_jaccard(target.words, candidate.words)
    ratio = min(character_counts[target.sample_id], character_counts[candidate.sample_id]) / max(
        character_counts[target.sample_id], character_counts[candidate.sample_id]
    )
    return (-dice, -lexical, -ratio, candidate.sample_id)


def verify_split_output(
    original: list[dict[str, Any]], generated: list[dict[str, Any]]
) -> dict[str, Any]:
    """Verify coverage, unchanged baseline conditions, labels, and source groups."""
    if len(original) != len(generated):
        raise ValueError("generated split changed the example count")
    source = {str(row["sample_id"]): row for row in original}
    if len(source) != len(original):
        raise ValueError("original split contains duplicate sample IDs")
    exact = 0
    fallback = 0
    for before, after in zip(original, generated, strict=True):
        if before["sample_id"] != after.get("sample_id"):
            raise ValueError("generated split changed sample ID order")
        for condition in ("random_distractors", "hard_distractors"):
            if (
                before["options_by_condition"][condition]
                != after["options_by_condition"][condition]
                or before["distractor_ids_by_condition"][condition]
                != after["distractor_ids_by_condition"][condition]
            ):
                raise ValueError("generated split modified a frozen baseline condition")
        condition = "exact_wordcount_hard"
        options = after["options_by_condition"].get(condition)
        distractor_ids = after["distractor_ids_by_condition"].get(condition)
        target_index = after.get("target_index")
        if (
            not isinstance(options, list)
            or len(options) != 4
            or not isinstance(distractor_ids, list)
            or len(distractor_ids) != 3
            or len(set(distractor_ids)) != 3
            or target_index not in range(4)
            or options[target_index] != after["target_text"]
            or len({normalize_transcript(value) for value in options}) != 4
        ):
            raise ValueError("generated condition is malformed or changes the answer")
        status = after.get("exact_wordcount_status")
        if status == "EXACT_WORDCOUNT":
            exact += 1
            if after.get("exact_wordcount_candidate_count", 0) < 3:
                raise ValueError("exact condition claims eligibility with fewer than 3 donors")
            if {len(value.split()) for value in options} != {len(after["target_text"].split())}:
                raise ValueError("exact condition contains a word-count mismatch")
            target = source[str(after["sample_id"])]
            target_text = normalize_transcript(str(after["target_text"]))
            expected_texts = {target_text}
            for donor_id in distractor_ids:
                donor = source.get(str(donor_id))
                if donor is None:
                    raise ValueError("exact distractor ID is outside its split")
                if (
                    donor["speaker_id"] == target["speaker_id"]
                    or donor["chapter_id"] == target["chapter_id"]
                ):
                    raise ValueError("exact distractor shares target speaker or chapter")
                expected_texts.add(normalize_transcript(str(donor["target_text"])))
            if {normalize_transcript(value) for value in options} != expected_texts:
                raise ValueError("exact distractor IDs do not match option text")
        elif status == "LEGACY_HARD_FALLBACK":
            fallback += 1
            if options != before["options_by_condition"]["hard_distractors"]:
                raise ValueError("fallback options differ from preserved legacy hard choices")
            if set(distractor_ids) != set(
                before["distractor_ids_by_condition"]["hard_distractors"]
            ):
                raise ValueError("fallback source IDs differ from legacy hard choices")
        else:
            raise ValueError("generated condition has an unknown status")
    if exact + fallback != len(original):
        raise ValueError("generated split validation did not classify every row")
    return {
        "rows": len(original),
        "exact_wordcount_rows": exact,
        "legacy_hard_fallback_rows": fallback,
        "sample_ids_and_order_preserved": True,
        "baseline_conditions_unchanged": True,
        "target_index_and_choice_identity_valid": True,
        "split_and_group_gates_passed": True,
    }


def build_split(
    rows: list[dict[str, Any]], pronunciations: dict[str, tuple[str, ...]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[TranscriptRecord] = []
    record_by_id: dict[str, TranscriptRecord] = {}
    normalized_by_id: dict[str, str] = {}
    character_count_by_id: dict[str, int] = {}
    bigrams_by_id: dict[str, Counter[tuple[str, str]]] = {}
    bigram_totals: dict[str, int] = {}
    by_length_and_word: dict[tuple[int, str], set[int]] = defaultdict(set)
    for index, row in enumerate(rows):
        record = make_transcript_record(
            str(row["sample_id"]),
            str(row["speaker_id"]),
            str(row["chapter_id"]),
            str(row["target_text"]),
            pronunciations,
        )
        if record is None:
            raise ValueError(f"CMUdict OOV in frozen example {row['sample_id']}")
        records.append(record)
        record_by_id[record.sample_id] = record
        normalized = normalize_transcript(record.text)
        normalized_by_id[record.sample_id] = normalized
        character_count_by_id[record.sample_id] = len(normalized)
        bigrams_by_id[record.sample_id] = Counter(
            zip(record.phonemes, record.phonemes[1:], strict=False)
        )
        bigram_totals[record.sample_id] = sum(bigrams_by_id[record.sample_id].values())
        for word in set(record.words):
            by_length_and_word[(len(record.words), word)].add(index)

    output: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    donor_usage: Counter[str] = Counter()
    candidate_pool_hist: Counter[int] = Counter()
    phoneme_similarity_pairs_ranked = 0
    for index, row in enumerate(rows):
        target = records[index]
        possible: set[int] = set()
        for word in set(target.words):
            possible.update(by_length_and_word[(len(target.words), word)])
        possible.discard(index)
        candidates = []
        target_normalized = normalized_by_id[target.sample_id]
        target_characters = max(1, len(target_normalized))
        for candidate_index in sorted(possible):
            candidate = records[candidate_index]
            if (
                candidate.speaker_id == target.speaker_id
                or candidate.chapter_id == target.chapter_id
                or normalized_by_id[candidate.sample_id] == target_normalized
            ):
                continue
            candidate_characters = character_count_by_id[candidate.sample_id]
            char_ratio = min(target_characters, candidate_characters) / max(
                target_characters, candidate_characters
            )
            if char_ratio >= 0.65 and vocabulary_jaccard(target.words, candidate.words) > 0.0:
                candidates.append(candidate)
        candidate_pool_hist[min(len(candidates), 10)] += 1
        phoneme_similarity_pairs_ranked += len(candidates)
        candidates = sorted(
            candidates,
            key=lambda candidate: _cheap_phoneme_rank(
                target,
                candidate,
                bigrams_by_id,
                bigram_totals,
                character_count_by_id,
            ),
        )
        exact_length = candidates[:3]

        updated = json.loads(json.dumps(row))
        options_by_condition = updated.get("options_by_condition")
        distractor_ids_by_condition = updated.get("distractor_ids_by_condition")
        target_index = updated.get("target_index")
        if (
            not isinstance(options_by_condition, dict)
            or not isinstance(distractor_ids_by_condition, dict)
            or not isinstance(target_index, int)
            or not 0 <= target_index < 4
        ):
            raise ValueError(f"malformed frozen options for {target.sample_id}")
        if len(exact_length) == 3:
            selected_ids = [match.sample_id for match in exact_length]
            status = "EXACT_WORDCOUNT"
        else:
            selected_ids = list(distractor_ids_by_condition["hard_distractors"])
            status = "LEGACY_HARD_FALLBACK"
        if len(set(selected_ids)) != 3:
            raise ValueError(
                f"selected distractors are not three unique choices for {target.sample_id}"
            )
        if status == "EXACT_WORDCOUNT":
            option_order = _choice_order(target.sample_id, selected_ids, target_index)
            choices = [
                str(row["target_text"]) if marker == "__TARGET__" else record_by_id[marker].text
                for marker in option_order
            ]
        else:
            choices = list(options_by_condition["hard_distractors"])
        if len({normalize_transcript(value) for value in choices}) != 4:
            raise ValueError(f"condition options are not unique for {target.sample_id}")
        for donor_id in selected_ids:
            donor_usage[donor_id] += 1
        if choices[target_index] != row["target_text"]:
            raise AssertionError("correct option position changed")
        word_counts = (
            {len(record_by_id[value].words) for value in selected_ids}
            if status == "EXACT_WORDCOUNT"
            else set()
        )
        if status == "EXACT_WORDCOUNT" and (
            len(word_counts) != 1 or next(iter(word_counts)) != len(target.words)
        ):
            raise AssertionError("exact-word-count condition contains a length mismatch")
        options_by_condition["exact_wordcount_hard"] = choices
        distractor_ids_by_condition["exact_wordcount_hard"] = selected_ids
        updated["exact_wordcount_status"] = status
        updated["exact_wordcount_candidate_count"] = len(candidates)
        output.append(updated)
        status_counts[status] += 1

    return output, {
        "rows": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "eligible_candidate_count_histogram_capped_at_10": dict(
            sorted(candidate_pool_hist.items())
        ),
        "phoneme_similarity_pairs_ranked": phoneme_similarity_pairs_ranked,
        "unique_distractor_sources": len(donor_usage),
        "max_distractor_source_reuse": max(donor_usage.values(), default=0),
        "condition_name": "exact_wordcount_hard",
        "fallback_condition": "legacy hard_distractors, explicitly flagged per row",
    }


def build_task(
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    pronunciations: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    _validate_split_identity(train, validation)
    train_output, train_summary = build_split(train, pronunciations)
    validation_output, validation_summary = build_split(validation, pronunciations)
    return {
        "format": "librispeech_exact_wordcount_hard_v1",
        "seed": SEED,
        "generation_policy": {
            "candidate_pool": "target transcripts in the same split only",
            "requirements": [
                "exact word-count match",
                "different speaker and chapter",
                "different normalized transcript",
                "at least one shared vocabulary word",
                "character-length ratio >= 0.65",
            ],
            "ranking": (
                "CMUdict first-pronunciation phoneme-bigram multiset Dice, then "
                "vocabulary overlap, character-length ratio, then sample ID"
            ),
            "candidate_order": "SHA-256 keyed deterministic order; preserve original target index",
            "no_candidate_policy": (
                "retain all rows and original hard distractors, flagged LEGACY_HARD_FALLBACK"
            ),
        },
        "train": {"examples": train_output, "summary": train_summary},
        "validation": {"examples": validation_output, "summary": validation_summary},
        "output_validation": {
            "train": verify_split_output(train, train_output),
            "validation": verify_split_output(validation, validation_output),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--cmudict", type=Path, required=True)
    parser.add_argument("--cmudict-license", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pins = {
        "train": (args.train_jsonl, TRAIN_SHA256),
        "validation": (args.validation_jsonl, VALIDATION_SHA256),
        "cmudict": (args.cmudict, CMUDICT_SHA256),
        "cmudict_license": (args.cmudict_license, CMUDICT_LICENSE_SHA256),
    }
    hashes = {name: sha256_file(path) for name, (path, _) in pins.items()}
    for name, (_, expected) in pins.items():
        if hashes[name] != expected:
            raise ValueError(f"{name} input SHA-256 mismatch")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite task output: {args.output_dir}")
    train = _read_jsonl(args.train_jsonl)
    validation = _read_jsonl(args.validation_jsonl)
    if len(train) != 13_902 or len(validation) != 3_467:
        raise ValueError("frozen task example count changed")
    pronunciations = parse_cmudict(args.cmudict.read_text(encoding="latin-1"))
    task = build_task(train, validation, pronunciations)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for split in ("train", "validation"):
        examples = task[split]["examples"]
        content = "".join(json.dumps(row, sort_keys=True) + "\n" for row in examples)
        (args.output_dir / f"{split}.jsonl").write_text(content, encoding="utf-8")
    report = {
        "format": task["format"],
        "seed": task["seed"],
        "generation_policy": task["generation_policy"],
        "input_sha256": hashes,
        "train": task["train"]["summary"],
        "validation": task["validation"]["summary"],
        "output_validation": task["output_validation"],
        "train_output_sha256": sha256_file(args.output_dir / "train.jsonl"),
        "validation_output_sha256": sha256_file(args.output_dir / "validation.jsonl"),
        "sealed_audit_opened": False,
        "model_loaded_or_run": False,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
