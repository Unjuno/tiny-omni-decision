"""Build a data-only FLEURS transcript-choice task from prior CMUdict-OOV groups.

The script never opens FLEURS dev/test media or sealed audit data. It reuses only
the prior frozen train-fit candidate pool, reserves a new group-disjoint subset
from previously unused train-source transcripts for development, and labels the
new hard-negative condition as lexical/length based (not phonetic).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.audit_fleurs_audio_archive_headers import (
    ARCHIVES as FLEURS_ARCHIVES,
)
from scripts.pretrained_reuse.audit_fleurs_audio_archive_headers import (
    METADATA_HASHES as FLEURS_AUDIO_METADATA_SHA256,
)
from scripts.pretrained_reuse.audit_fleurs_en_us_metadata import (
    DATASET,
    REVISION,
    read_tsv,
    sha256_file,
)
from scripts.pretrained_reuse.audit_fleurs_en_us_metadata import (
    EXPECTED_SHA256 as FLEURS_TSV_SHA256,
)
from scripts.pretrained_reuse.build_fleurs_transcript_choice_manifest import (
    CMUDICT_LICENSE_SHA256,
    CMUDICT_REVISION,
    CMUDICT_SHA256,
    FLEURS_AUDIO_RECEIPT_SHA256,
    _sentence_groups,
    _stable_seed,
)
from tiny_omni_decision.audio_hard_negatives import (
    normalize_transcript,
    parse_cmudict,
    transcript_phonemes,
    vocabulary_jaccard,
)

SEED = 17
CONDITIONS = ("random", "lexical_length_hard")
PRIOR_MANIFEST_FILE_SHA256 = "9c1d215a6ea8c72dd34ed37340a209da430e5037fd911ba39f3c4551539ad68e"
PRIOR_MANIFEST_CANONICAL_SHA256 = "f25659f37b2b1d8c79011a15cf1c5b7f201a1abaefa6f71a377617e1674ce1b0"
VALIDATION_FRACTION = 0.5
MIN_LENGTH_RATIO = 0.85


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _word_count(group: dict[str, Any]) -> int:
    return len(normalize_transcript(group["text"]).split())


def _length_ratio(left: str, right: str) -> float:
    left_length, right_length = max(1, len(left)), max(1, len(right))
    return min(left_length, right_length) / max(left_length, right_length)


def _split_oov_groups(
    groups: dict[int, dict[str, Any]], *, seed: int, validation_fraction: float
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    by_word_count: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for group in groups.values():
        by_word_count[_word_count(group)].append(group)
    fit_groups: dict[int, dict[str, Any]] = {}
    dev_groups: dict[int, dict[str, Any]] = {}
    for bucket_word_count, bucket in by_word_count.items():
        bucket.sort(
            key=lambda row: _stable_seed(
                seed, f"unused_oov_dev_{bucket_word_count}", int(row["sentence_id"])
            )
        )
        if len(bucket) >= 4:
            dev_count = min(len(bucket) - 1, max(1, round(len(bucket) * validation_fraction)))
        else:
            dev_count = 0
        dev_groups.update({int(row["sentence_id"]): row for row in bucket[:dev_count]})
        fit_groups.update({int(row["sentence_id"]): row for row in bucket[dev_count:]})
    if not fit_groups or not dev_groups:
        raise ValueError("OOV split must produce both fitting and development source groups")
    if set(fit_groups) & set(dev_groups):
        raise ValueError("OOV fitting and development groups overlap")
    return fit_groups, dev_groups


def _ranked_lexical_candidates(
    target: dict[str, Any], candidates: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    target_words = tuple(normalize_transcript(target["text"]).split())
    target_norm = normalize_transcript(target["text"])
    matches = []
    for candidate in candidates.values():
        candidate_id = int(candidate["sentence_id"])
        candidate_norm = normalize_transcript(candidate["text"])
        if candidate_id == int(target["sentence_id"]) or candidate_norm == target_norm:
            continue
        if _word_count(candidate) != len(target_words):
            continue
        length_ratio = _length_ratio(target_norm, candidate_norm)
        if length_ratio < MIN_LENGTH_RATIO:
            continue
        candidate_words = tuple(candidate_norm.split())
        jaccard = vocabulary_jaccard(target_words, candidate_words)
        if jaccard <= 0:
            continue
        matches.append(
            {
                "sentence_id": candidate_id,
                "text": candidate["text"],
                "normalized_text": candidate_norm,
                "word_count": len(candidate_words),
                "word_count_delta": 0,
                "character_length_ratio": length_ratio,
                "vocabulary_jaccard": jaccard,
            }
        )
    matches.sort(
        key=lambda row: (
            -row["vocabulary_jaccard"],
            -row["character_length_ratio"],
            _stable_seed(SEED, "lexical_candidate_order", row["sentence_id"]),
        )
    )
    return matches


def _random_candidates(
    target: dict[str, Any], candidates: dict[int, dict[str, Any]], hard_ids: set[int], seed: int
) -> list[dict[str, Any]]:
    target_norm = normalize_transcript(target["text"])
    target_words = tuple(target_norm.split())
    pool = []
    for candidate in candidates.values():
        candidate_id = int(candidate["sentence_id"])
        candidate_norm = normalize_transcript(candidate["text"])
        if candidate_id == int(target["sentence_id"]) or candidate_id in hard_ids:
            continue
        if candidate_norm == target_norm or _word_count(candidate) != len(target_words):
            continue
        ratio = _length_ratio(target_norm, candidate_norm)
        if ratio < MIN_LENGTH_RATIO:
            continue
        pool.append(
            {
                "sentence_id": candidate_id,
                "text": candidate["text"],
                "normalized_text": candidate_norm,
                "word_count": len(candidate_norm.split()),
                "word_count_delta": 0,
                "character_length_ratio": ratio,
                "vocabulary_jaccard": vocabulary_jaccard(
                    target_words, tuple(candidate_norm.split())
                ),
            }
        )
    if len(pool) < 3:
        return []
    pool.sort(key=lambda row: _stable_seed(seed, "random_candidate_order", row["sentence_id"]))
    return pool[:3]


def _metadata_baseline(examples: list[dict[str, Any]]) -> dict[str, Any]:
    by_group = {int(row["sentence_id"]): row for row in examples}
    result = {}
    for condition in CONDITIONS:
        totals = Counter()
        tied = Counter()
        for row in by_group.values():
            options = row["options_by_condition"][condition]
            word_lengths = [len(normalize_transcript(text).split()) for text in options]
            char_lengths = [len(normalize_transcript(text)) for text in options]
            median = sorted(word_lengths)[len(word_lengths) // 2]
            rules = {
                "longest_word_count": word_lengths,
                "shortest_word_count": [-value for value in word_lengths],
                "longest_character_length": char_lengths,
                "shortest_character_length": [-value for value in char_lengths],
                "closest_to_median_word_count": [-abs(value - median) for value in word_lengths],
            }
            for name, scores in rules.items():
                best = max(scores)
                winners = [index for index, score in enumerate(scores) if score == best]
                totals[name] += int(row["target_index"] in winners) / len(winners)
                tied[name] += len(winners) > 1
        count = len(by_group)
        result[condition] = {
            "sentence_groups": count,
            "uniform_chance_accuracy": 0.25,
            "heuristic_expected_accuracy": {
                name: round(float(score) / count, 6) for name, score in totals.items()
            },
            "heuristic_tie_fraction": {
                name: round(float(value) / count, 6) for name, value in tied.items()
            },
        }
    return result


def _build_examples(
    groups: dict[int, dict[str, Any]], candidates: dict[int, dict[str, Any]], split: str
) -> tuple[list[dict[str, Any]], Counter[str]]:
    eligible: dict[int, dict[str, Any]] = {}
    rejected = Counter()
    for sentence_id, target in groups.items():
        ranked = _ranked_lexical_candidates(target, candidates)
        hard = ranked[:3]
        if len(hard) != 3:
            rejected["fewer_than_three_lexical_length_hard_negatives"] += 1
            continue
        random_options = _random_candidates(
            target,
            candidates,
            {int(row["sentence_id"]) for row in hard},
            seed=_stable_seed(SEED, split, sentence_id),
        )
        if len(random_options) != 3:
            rejected["fewer_than_three_length_matched_random_negatives"] += 1
            continue
        eligible[sentence_id] = {"hard": hard, "random": random_options}

    ordered_ids = sorted(eligible)
    random.Random(_stable_seed(SEED, split, -1)).shuffle(ordered_ids)
    target_positions = {sentence_id: index % 4 for index, sentence_id in enumerate(ordered_ids)}
    examples = []
    for sentence_id in sorted(eligible):
        group = groups[sentence_id]
        target_index = target_positions[sentence_id]
        distractors = {
            "random": eligible[sentence_id]["random"],
            "lexical_length_hard": eligible[sentence_id]["hard"],
        }
        options_by_condition = {}
        for condition in CONDITIONS:
            options = [row["text"] for row in distractors[condition]]
            options.insert(target_index, group["text"])
            if len({normalize_transcript(text) for text in options}) != 4:
                raise ValueError("duplicate normalized option content")
            options_by_condition[condition] = options
        for recording in group["recordings"]:
            examples.append(
                {
                    "sentence_id": sentence_id,
                    "split": split,
                    "audio_file": recording["file_name"],
                    "num_samples": recording["num_samples"],
                    "duration_seconds": recording["num_samples"] / 16_000,
                    "question": "Which exact transcript matches the spoken audio?",
                    "target_text": group["text"],
                    "target_index": target_index,
                    "options_by_condition": options_by_condition,
                    "distractors": distractors,
                }
            )
    return examples, rejected


def build_manifest(
    train_rows: list[dict[str, Any]],
    prior_manifest: dict[str, Any],
    pronunciations: dict[str, tuple[str, ...]],
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    if seed != SEED:
        raise ValueError("this frozen data preflight uses seed 17")
    all_train = _sentence_groups(train_rows)
    normalized_group_ids: dict[str, list[int]] = defaultdict(list)
    for sentence_id, group in all_train.items():
        normalized_group_ids[group["normalized_text"]].append(sentence_id)
    duplicates = {text: ids for text, ids in normalized_group_ids.items() if len(ids) > 1}
    if duplicates:
        raise ValueError("duplicate normalized transcript content across source groups")
    fit_ids = set(
        map(
            int,
            prior_manifest["candidate_source_pools"]["train_fit_target_and_negative_group_ids"],
        )
    )
    prior_dev_negative_ids = set(
        map(
            int,
            prior_manifest["candidate_source_pools"]["dev_negative_group_ids_held_out_from_fit"],
        )
    )
    if fit_ids & prior_dev_negative_ids:
        raise ValueError("prior fit and validation-negative source groups overlap")
    if not fit_ids | prior_dev_negative_ids <= set(all_train):
        raise ValueError("prior manifest contains source IDs absent from pinned train TSV")

    oov_groups = {
        sentence_id: group
        for sentence_id, group in all_train.items()
        if transcript_phonemes(group["text"], pronunciations) is None
    }
    if set(oov_groups) & (fit_ids | prior_dev_negative_ids):
        raise ValueError("new OOV candidate groups overlap a prior manifest source group")
    fit_oov, dev_oov = _split_oov_groups(
        oov_groups, seed=seed, validation_fraction=VALIDATION_FRACTION
    )
    train_groups = {sentence_id: all_train[sentence_id] for sentence_id in fit_ids} | fit_oov
    if set(train_groups) & set(dev_oov):
        raise ValueError("new fitting and development source groups overlap")
    train_texts = {group["normalized_text"] for group in train_groups.values()}
    dev_texts = {group["normalized_text"] for group in dev_oov.values()}
    if train_texts & dev_texts:
        raise ValueError("normalized transcript content overlaps between fit and development")
    prior_input_texts = set()
    for split_examples in prior_manifest.get("examples", {}).values():
        for row in split_examples:
            prior_input_texts.add(normalize_transcript(row["target_text"]))
            for options in row["options_by_condition"].values():
                prior_input_texts.update(normalize_transcript(text) for text in options)
    if dev_texts & prior_input_texts:
        raise ValueError(
            "new development transcript content appeared in prior fit/evaluation inputs"
        )

    train_examples, train_rejected = _build_examples(train_groups, train_groups, "train")
    dev_examples, dev_rejected = _build_examples(dev_oov, dev_oov, "dev")
    if not train_examples or not dev_examples:
        raise ValueError("four-choice task construction produced an empty split")
    train_ids = set(train_groups)
    dev_ids = set(dev_oov)
    dev_option_texts = {
        normalize_transcript(text)
        for row in dev_examples
        for options in row["options_by_condition"].values()
        for text in options
    }
    fit_option_texts = {
        normalize_transcript(text)
        for row in train_examples
        for options in row["options_by_condition"].values()
        for text in options
    }
    train_audio = {row["audio_file"] for row in train_examples}
    dev_audio = {row["audio_file"] for row in dev_examples}
    if train_ids & dev_ids or train_audio & dev_audio or fit_option_texts & dev_option_texts:
        raise ValueError("fit/dev source, audio, or normalized option-content overlap detected")

    example_groups = {
        split: len({int(row["sentence_id"]) for row in examples})
        for split, examples in (("train", train_examples), ("dev", dev_examples))
    }
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "frozen_data_preflight",
        "task": "four_choice_spoken_transcript_matching_oov_lexical",
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "phoneme_lexicon_revision": CMUDICT_REVISION,
        "seed": seed,
        "conditions": list(CONDITIONS),
        "question": "Which exact transcript matches the spoken audio?",
        "options": 4,
        "negative_policy": {
            "random": "same normalized word count and character length ratio >= 0.85",
            "lexical_length_hard": (
                "same normalized word count, character length ratio >= 0.85, and at least one "
                "shared normalized token; ranked by vocabulary Jaccard"
            ),
            "phoneme_similarity_claimed": False,
            "minimum_character_length_ratio": MIN_LENGTH_RATIO,
        },
        "candidate_source_pools": {
            "train_prior_fit_candidate_group_ids": sorted(fit_ids),
            "train_previously_unused_oov_group_ids": sorted(fit_oov),
            "dev_previously_unused_oov_group_ids": sorted(dev_ids),
        },
        "group_counts": {
            "all_train_source_groups": len(all_train),
            "prior_fit_candidate_groups_reused_for_new_fit": len(fit_ids),
            "prior_validation_negative_groups_excluded_from_new_fit": len(prior_dev_negative_ids),
            "previously_unused_oov_groups": len(oov_groups),
            "new_oov_fit_groups": len(fit_oov),
            "new_oov_dev_candidate_groups": len(dev_oov),
            "eligible_examples_by_source_group": example_groups,
            "unique_audio_recordings": {
                "train": len(train_audio),
                "dev": len(dev_audio),
            },
            "rejected_targets": {
                "train": dict(train_rejected),
                "dev": dict(dev_rejected),
            },
        },
        "source_constraints": {
            "dev_target_novelty_shortcut": (
                "blocked; all dev targets and option transcripts come from prior-unused OOV "
                "train-source groups absent from every new fit input"
            ),
            "fit_dev_source_group_overlap": 0,
            "fit_dev_audio_filename_overlap": 0,
            "fit_dev_normalized_option_content_overlap": 0,
            "prior_dev_negative_pool_reused_for_fit": False,
            "prior_dev_groups_reused": False,
            "prior_fit_or_validation_option_content_overlap": 0,
            "fleurs_official_dev_or_test_opened": False,
            "sealed_audit_opened": False,
            "speaker_identity_available": False,
            "speaker_disjointness_verified": False,
            "validation_used_for_checkpoint_selection": True,
            "language_condition_applies_to_hard_negative": False,
        },
        "metadata_only_baselines": {
            "dev": _metadata_baseline(dev_examples),
        },
        "examples": {"train": train_examples, "dev": dev_examples},
    }
    result["canonical_manifest_sha256"] = hashlib.sha256(
        json.dumps(result, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return result


def _validate_receipts(
    train_tsv: Path,
    cmudict: Path,
    cmudict_license: Path,
    source_receipt: Path,
    train_audio_receipt: Path,
) -> dict[str, str]:
    if sha256_file(train_tsv) != FLEURS_TSV_SHA256["train"]:
        raise ValueError("FLEURS train TSV differs from pinned revision")
    if sha256_file(cmudict) != CMUDICT_SHA256:
        raise ValueError("CMUdict differs from pinned revision")
    if sha256_file(cmudict_license) != CMUDICT_LICENSE_SHA256:
        raise ValueError("CMUdict license text differs from the audited copy")
    if sha256_file(train_audio_receipt) != FLEURS_AUDIO_RECEIPT_SHA256["train"]:
        raise ValueError("train audio integrity receipt is not the audited receipt")
    receipt = json.loads(source_receipt.read_text(encoding="utf-8"))
    if receipt.get("dataset") != DATASET or receipt.get("revision") != REVISION:
        raise ValueError("FLEURS source receipt does not match pinned revision")
    if receipt.get("downloaded_files", {}).get("train.tsv", {}).get("sha256") != sha256_file(
        train_tsv
    ):
        raise ValueError("source receipt does not bind the supplied train TSV")
    audio_receipt = json.loads(train_audio_receipt.read_text(encoding="utf-8"))
    archive = FLEURS_ARCHIVES["train"]
    if (
        audio_receipt.get("dataset") != DATASET
        or audio_receipt.get("revision") != REVISION
        or audio_receipt.get("split") != "train"
        or audio_receipt.get("archive_sha256") != archive["sha256"]
        or audio_receipt.get("archive_bytes") != archive["bytes"]
        or audio_receipt.get("metadata_tsv_sha256") != FLEURS_AUDIO_METADATA_SHA256["train"]
        or audio_receipt.get("missing_or_extra_members") != 0
        or audio_receipt.get("waveform_samples_decoded") is not True
        or audio_receipt.get("test_split_downloaded_or_read") is not False
    ):
        raise ValueError("train audio integrity receipt failed pinned checks")
    return {
        "train_tsv_sha256": sha256_file(train_tsv),
        "cmudict_sha256": sha256_file(cmudict),
        "cmudict_license_sha256": sha256_file(cmudict_license),
        "source_receipt_sha256": sha256_file(source_receipt),
        "train_audio_integrity_receipt_sha256": sha256_file(train_audio_receipt),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tsv", type=Path, required=True)
    parser.add_argument("--cmudict", type=Path, required=True)
    parser.add_argument("--cmudict-license", type=Path, required=True)
    parser.add_argument("--source-receipt", type=Path, required=True)
    parser.add_argument("--train-audio-receipt", type=Path, required=True)
    parser.add_argument("--prior-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha256_file(args.prior_manifest) != PRIOR_MANIFEST_FILE_SHA256:
        raise ValueError("prior FLEURS manifest file hash differs from pinned attempt-07")
    prior = json.loads(args.prior_manifest.read_text(encoding="utf-8"))
    if (
        prior.get("dataset_revision") != REVISION
        or prior.get("canonical_manifest_sha256") != PRIOR_MANIFEST_CANONICAL_SHA256
        or prior.get("status") != "frozen_data_preflight"
    ):
        raise ValueError("prior manifest is not the corrected frozen attempt-07")
    hashes = _validate_receipts(
        args.train_tsv,
        args.cmudict,
        args.cmudict_license,
        args.source_receipt,
        args.train_audio_receipt,
    )
    result = build_manifest(
        read_tsv(args.train_tsv),
        prior,
        parse_cmudict(args.cmudict.read_text(encoding="latin-1")),
    )
    result["source_hashes"] = {
        **hashes,
        "prior_manifest_file_sha256": sha256_file(args.prior_manifest),
        "prior_manifest_canonical_sha256": PRIOR_MANIFEST_CANONICAL_SHA256,
    }
    result["canonical_manifest_sha256"] = hashlib.sha256(
        json.dumps(
            {key: value for key, value in result.items() if key != "canonical_manifest_sha256"},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "canonical_manifest_sha256": result["canonical_manifest_sha256"],
                "group_counts": result["group_counts"],
                "metadata_only_baselines": result["metadata_only_baselines"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
