"""Freeze grouped four-choice FLEURS transcript tasks from pinned train/dev data.

The script reads only the pinned English train/dev TSVs and the independently
pinned CMUdict lexicon. It never reads or downloads FLEURS test data or audio
payloads. Audio integrity and file-to-row correspondence are inherited from
the separately hash-verified archive receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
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
from tiny_omni_decision.audio_hard_negatives import (
    multiset_dice_similarity,
    normalize_transcript,
    parse_cmudict,
    phoneme_sequence_similarity,
    transcript_phonemes,
    vocabulary_jaccard,
)

CMUDICT_REVISION = "cmusphinx/cmudict@74790861f652b15e4ac49015a90074ad62a27690"
CMUDICT_SHA256 = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
CMUDICT_LICENSE_SHA256 = "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a"
FLEURS_AUDIO_RECEIPT_SHA256 = {
    "train": "7053b3a191be357a0cb34f33721c78e00ea41988bb798791eeed2494d650d89c",
    "dev": "4ef8a9a702ffd539e247157e58f84df42cc072151b9900b24dda95f6525fce50",
}
QUESTION = "Which exact transcript matches the spoken audio?"
CHOICE_CONDITIONS = ("random", "phoneme_lexical_length_hard")
CANDIDATE_POOL_RESERVE_FRACTION = 0.20


def _stable_seed(seed: int, split: str, sentence_id: int) -> int:
    payload = f"{seed}:{split}:{sentence_id}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _sentence_groups(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    groups: dict[int, dict[str, Any]] = {}
    filenames: set[str] = set()
    for row in rows:
        sentence_id = int(row["sentence_id"])
        text = str(row["transcription"])
        normalized = normalize_transcript(text)
        filename = str(row["file_name"])
        if filename in filenames:
            raise ValueError(f"duplicate audio filename in split: {filename}")
        filenames.add(filename)
        current = groups.setdefault(
            sentence_id,
            {
                "sentence_id": sentence_id,
                "text": text,
                "normalized_text": normalized,
                "recordings": [],
            },
        )
        if current["normalized_text"] != normalized:
            raise ValueError(f"sentence group {sentence_id} has conflicting transcripts")
        current["recordings"].append(
            {
                "file_name": filename,
                "num_samples": int(row["num_samples"]),
                "gender": str(row["gender"]).casefold(),
            }
        )
    return groups


def _split_train_candidate_pool(
    phonemized: dict[int, dict[str, Any]],
    *,
    seed: int,
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Reserve train transcripts for dev negatives without exposing them to fitting."""
    by_word_count: dict[int, list[dict[str, Any]]] = {}
    for row in phonemized.values():
        by_word_count.setdefault(len(row["words"]), []).append(row)
    fit_pool = {}
    reserved_pool = {}
    for bucket in by_word_count.values():
        ordered = sorted(
            bucket,
            key=lambda row: _stable_seed(seed, "heldout_distractor", row["sentence_id"]),
        )
        reserve_count = (
            min(len(ordered) - 1, max(1, round(len(ordered) * CANDIDATE_POOL_RESERVE_FRACTION)))
            if len(ordered) >= 4
            else 0
        )
        for row in ordered[:reserve_count]:
            reserved_pool[int(row["sentence_id"])] = row
        for row in ordered[reserve_count:]:
            fit_pool[int(row["sentence_id"])] = row
    if not fit_pool:
        raise ValueError("could not create a fitting target pool")
    if set(fit_pool) & set(reserved_pool):
        raise ValueError("fitting and held-out distractor source groups overlap")
    return fit_pool, reserved_pool


def _phoneme_hard_candidates(
    target: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    count: int = 3,
) -> list[dict[str, Any]]:
    target_words = target["words"]
    target_phones = target["phonemes"]
    target_norm = target["normalized_text"]
    target_char_len = max(1, len(target_norm))
    matches = []
    for candidate in candidates:
        if candidate["sentence_id"] == target["sentence_id"]:
            continue
        if candidate["normalized_text"] == target_norm:
            continue
        word_delta = abs(len(target_words) - len(candidate["words"]))
        if word_delta != 0:
            continue
        candidate_char_len = max(1, len(candidate["normalized_text"]))
        length_ratio = min(target_char_len, candidate_char_len) / max(
            target_char_len, candidate_char_len
        )
        if length_ratio < 0.85:
            continue
        jaccard = vocabulary_jaccard(target_words, candidate["words"])
        if jaccard <= 0:
            continue
        phone_similarity = phoneme_sequence_similarity(target_phones, candidate["phonemes"])
        phone_dice = multiset_dice_similarity(target_phones, candidate["phonemes"])
        matches.append(
            {
                "sentence_id": candidate["sentence_id"],
                "text": candidate["text"],
                "normalized_text": candidate["normalized_text"],
                "word_count": len(candidate["words"]),
                "phoneme_similarity": phone_similarity,
                "phoneme_bigram_dice": phone_dice,
                "vocabulary_jaccard": jaccard,
                "word_count_delta": word_delta,
                "character_length_ratio": length_ratio,
            }
        )
    matches.sort(
        key=lambda item: (
            -item["phoneme_similarity"],
            -item["vocabulary_jaccard"],
            item["word_count_delta"],
            -item["character_length_ratio"],
            item["sentence_id"],
        )
    )
    return matches[:count]


def _random_candidates(
    target: dict[str, Any],
    candidates: list[dict[str, Any]],
    hard: list[dict[str, Any]],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    hard_ids = {int(item["sentence_id"]) for item in hard}
    pool = [
        candidate
        for candidate in candidates
        if candidate["sentence_id"] != target["sentence_id"]
        and candidate["normalized_text"] != target["normalized_text"]
        and candidate["sentence_id"] not in hard_ids
        and len(candidate["words"]) == len(target["words"])
        and min(len(target["normalized_text"]), len(candidate["normalized_text"]))
        / max(len(target["normalized_text"]), len(candidate["normalized_text"]))
        >= 0.85
    ]
    if len(pool) < 3:
        return []
    rng = random.Random(_stable_seed(seed, "random", int(target["sentence_id"])))
    selected = rng.sample(pool, 3)
    result = []
    for candidate in selected:
        target_len = max(1, len(target["normalized_text"]))
        candidate_len = max(1, len(candidate["normalized_text"]))
        result.append(
            {
                "sentence_id": candidate["sentence_id"],
                "text": candidate["text"],
                "normalized_text": candidate["normalized_text"],
                "word_count": len(candidate["words"]),
                "phoneme_similarity": phoneme_sequence_similarity(
                    target["phonemes"], candidate["phonemes"]
                ),
                "phoneme_bigram_dice": multiset_dice_similarity(
                    target["phonemes"], candidate["phonemes"]
                ),
                "vocabulary_jaccard": vocabulary_jaccard(target["words"], candidate["words"]),
                "word_count_delta": abs(len(target["words"]) - len(candidate["words"])),
                "character_length_ratio": min(target_len, candidate_len)
                / max(target_len, candidate_len),
            }
        )
    return result


def _hardness_summary(examples: list[dict[str, Any]], condition: str) -> dict[str, float | int]:
    group_examples = {int(example["sentence_id"]): example for example in examples}
    rows = [
        distractor
        for example in group_examples.values()
        for distractor in example["distractors"][condition]
    ]
    if not rows:
        return {"distractors": 0}
    fields = (
        "phoneme_similarity",
        "phoneme_bigram_dice",
        "vocabulary_jaccard",
        "word_count_delta",
        "character_length_ratio",
    )
    return {
        "distractors": len(rows),
        **{
            f"mean_{field}": round(sum(float(row[field]) for row in rows) / len(rows), 6)
            for field in fields
        },
    }


def _metadata_only_baselines(examples: list[dict[str, Any]]) -> dict[str, Any]:
    by_group: dict[int, dict[str, Any]] = {}
    for example in examples:
        by_group.setdefault(int(example["sentence_id"]), example)
    baselines = {}
    for condition in CHOICE_CONDITIONS:
        totals = Counter()
        tied = Counter()
        for example in by_group.values():
            options = example["options_by_condition"][condition]
            option_words = [len(normalize_transcript(text).split()) for text in options]
            option_characters = [len(normalize_transcript(text)) for text in options]
            rules = {
                "longest_word_count": option_words,
                "shortest_word_count": [-value for value in option_words],
                "longest_character_length": option_characters,
                "shortest_character_length": [-value for value in option_characters],
                "closest_to_median_word_count": [
                    -abs(value - sorted(option_words)[len(option_words) // 2])
                    for value in option_words
                ],
            }
            for name, scores in rules.items():
                best = max(scores)
                winners = [index for index, score in enumerate(scores) if score == best]
                totals[name] += int(example["target_index"] in winners) / len(winners)
                tied[name] += len(winners) > 1
        count = len(by_group)
        baselines[condition] = {
            "sentence_groups": count,
            "uniform_chance_accuracy": 0.25,
            "heuristic_expected_accuracy": {
                name: round(float(score) / count, 6) if count else None
                for name, score in totals.items()
            },
            "heuristic_tie_fraction": {
                name: round(float(value) / count, 6) if count else None
                for name, value in tied.items()
            },
        }
    return baselines


def build_manifest(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    pronunciations: dict[str, tuple[str, ...]],
    *,
    seed: int = 17,
) -> dict[str, Any]:
    train_groups = _sentence_groups(train_rows)
    dev_groups = _sentence_groups(dev_rows)
    train_ids = set(train_groups)
    dev_ids = set(dev_groups)
    if train_ids & dev_ids:
        raise ValueError("FLEURS sentence groups cross train/dev")
    train_texts = {group["normalized_text"] for group in train_groups.values()}
    dev_texts = {group["normalized_text"] for group in dev_groups.values()}
    train_filenames = {
        recording["file_name"]
        for group in train_groups.values()
        for recording in group["recordings"]
    }
    dev_filenames = {
        recording["file_name"] for group in dev_groups.values() for recording in group["recordings"]
    }
    if train_texts & dev_texts:
        raise ValueError("normalized transcript content crosses train/dev")
    if train_filenames & dev_filenames:
        raise ValueError("audio filenames cross train/dev")

    phonemized: dict[str, dict[int, dict[str, Any]]] = {"train": {}, "dev": {}}
    excluded_oov = Counter()
    for split, groups in (("train", train_groups), ("dev", dev_groups)):
        for sentence_id, group in groups.items():
            encoded = transcript_phonemes(group["text"], pronunciations)
            if encoded is None:
                excluded_oov[split] += 1
                continue
            words, phones = encoded
            phonemized[split][sentence_id] = {
                **group,
                "words": words,
                "phonemes": phones,
            }

    fit_train_groups, dev_negative_pool = _split_train_candidate_pool(
        phonemized["train"], seed=seed
    )
    target_groups_by_split = {"train": fit_train_groups, "dev": phonemized["dev"]}
    candidate_pools = {"train": fit_train_groups, "dev": dev_negative_pool}
    train_fit_texts = {group["normalized_text"] for group in fit_train_groups.values()}
    dev_option_texts = {group["normalized_text"] for group in phonemized["dev"].values()}
    dev_option_texts.update(group["normalized_text"] for group in dev_negative_pool.values())
    if train_fit_texts & dev_option_texts:
        raise ValueError("fit train text overlaps a dev target or held-out dev distractor")

    examples_by_split: dict[str, list[dict[str, Any]]] = {}
    excluded_no_hard = Counter()
    excluded_no_random = Counter()
    for split, groups in target_groups_by_split.items():
        # Dev negatives are drawn from a deterministic train-source partition withheld
        # from every fitting target/option, so all dev option text is unseen at fit time.
        candidate_pool = list(candidate_pools[split].values())
        eligible_groups = []
        built: dict[int, dict[str, Any]] = {}
        for sentence_id, target in groups.items():
            hard = _phoneme_hard_candidates(target, candidate_pool)
            if len(hard) != 3:
                excluded_no_hard[split] += 1
                continue
            random_set = _random_candidates(target, candidate_pool, hard, seed=seed)
            if len(random_set) != 3:
                excluded_no_random[split] += 1
                continue
            built[sentence_id] = {
                "target": target,
                "distractors": {
                    "random": random_set,
                    "phoneme_lexical_length_hard": hard,
                },
            }
            eligible_groups.append(sentence_id)

        order = sorted(eligible_groups)
        random.Random(_stable_seed(seed, split, -1)).shuffle(order)
        target_index = {sentence_id: position % 4 for position, sentence_id in enumerate(order)}
        examples: list[dict[str, Any]] = []
        for sentence_id in sorted(eligible_groups):
            choice = built[sentence_id]
            index = target_index[sentence_id]
            target = choice["target"]
            for recording in target["recordings"]:
                options_by_condition = {}
                for condition in CHOICE_CONDITIONS:
                    negatives = choice["distractors"][condition]
                    options = [item["text"] for item in negatives]
                    options.insert(index, target["text"])
                    if len(set(map(normalize_transcript, options))) != 4:
                        raise ValueError(f"non-unique normalized options in {split}/{sentence_id}")
                    options_by_condition[condition] = options
                examples.append(
                    {
                        "split": split,
                        "sentence_id": sentence_id,
                        "audio_file": recording["file_name"],
                        "num_samples": recording["num_samples"],
                        "duration_seconds": round(recording["num_samples"] / 16_000, 5),
                        "question": QUESTION,
                        "target_index": index,
                        "target_text": target["text"],
                        "options_by_condition": options_by_condition,
                        "distractors": choice["distractors"],
                    }
                )
        examples_by_split[split] = examples

    position_counts = {}
    for split in ("train", "dev"):
        group_positions = {
            example["sentence_id"]: example["target_index"] for example in examples_by_split[split]
        }
        position_counts[split] = {
            str(position): sum(value == position for value in group_positions.values())
            for position in range(4)
        }
    condition_summary = {
        split: {
            condition: _hardness_summary(examples_by_split[split], condition)
            for condition in CHOICE_CONDITIONS
        }
        for split in ("train", "dev")
    }
    return {
        "schema_version": 1,
        "status": "frozen_data_preflight",
        "task": "four_choice_spoken_transcript_matching",
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "seed": seed,
        "question": QUESTION,
        "options": 4,
        "conditions": list(CHOICE_CONDITIONS),
        "target_option_position_balanced_by_sentence_group": position_counts,
        "source_constraints": {
            "audio_payload_read": False,
            "fleurs_test_read_or_downloaded": False,
            "sealed_audit_read": False,
            "validation_used_for_checkpoint_selection": False,
            "candidate_transcripts_for_each_split": (
                "fit train groups for training; separate held-out train-source groups "
                "for dev negatives"
            ),
            "dev_target_novelty_shortcut": (
                "blocked; every dev target and negative transcript is absent from fit inputs"
            ),
            "option_length_shortcut": (
                "controlled by exact word count and >=0.85 character-length ratio"
            ),
            "cross_split_sentence_id_overlap": 0,
            "cross_split_normalized_transcript_overlap": 0,
            "cross_split_audio_filename_overlap": 0,
            "fit_train_vs_dev_negative_group_overlap": 0,
            "fit_train_vs_dev_option_normalized_text_overlap": 0,
            "speaker_identity_available": False,
            "audio_files_match_pinned_archive_receipts": True,
            "license": "CC BY 4.0; retain FLEURS and FLORES-101 attribution",
        },
        "distractor_policy": {
            "random": (
                "seeded same-split sample with exact word count and character-length ratio "
                ">=0.85; excludes target and hard set"
            ),
            "phoneme_lexical_length_hard": (
                "CMUdict phoneme sequence ranked; exact word count; "
                "character length ratio >=0.85; shared vocabulary required"
            ),
            "hard_thresholds": {
                "maximum_word_count_delta": 0,
                "minimum_character_length_ratio": 0.85,
                "minimum_vocabulary_jaccard_exclusive": 0.0,
                "hard_count": 3,
            },
            "same_target_position_across_conditions": True,
            "phoneme_claim_source": CMUDICT_REVISION,
        },
        "group_counts": {
            "train_source_groups": len(train_groups),
            "dev_source_groups": len(dev_groups),
            "train_phonemizable_groups": len(phonemized["train"]),
            "dev_phonemizable_groups": len(phonemized["dev"]),
            "fit_train_target_source_groups": len(fit_train_groups),
            "heldout_dev_negative_source_groups": len(dev_negative_pool),
            "excluded_oov_groups": dict(excluded_oov),
            "excluded_no_three_hard_negatives": dict(excluded_no_hard),
            "excluded_no_three_random_negatives": dict(excluded_no_random),
            "eligible_groups": {
                split: len({item["sentence_id"] for item in examples_by_split[split]})
                for split in ("train", "dev")
            },
            "audio_examples": {split: len(examples_by_split[split]) for split in ("train", "dev")},
        },
        "candidate_source_pools": {
            "train_fit_target_and_negative_group_ids": sorted(fit_train_groups),
            "dev_negative_group_ids_held_out_from_fit": sorted(dev_negative_pool),
        },
        "hardness_summary": condition_summary,
        "metadata_only_baselines": {
            split: _metadata_only_baselines(examples_by_split[split]) for split in ("train", "dev")
        },
        "long_audio": {
            split: {
                "recordings_over_30_seconds": sum(
                    example["duration_seconds"] > 30 for example in examples_by_split[split]
                ),
                "groups_with_only_over_30_second_recordings": sum(
                    all(record["num_samples"] > 30 * 16_000 for record in group["recordings"])
                    for group in (train_groups if split == "train" else dev_groups).values()
                ),
                "policy": (
                    "No truncation/exclusion is applied here; Path A audio extraction "
                    "must chunk clips longer than 30 seconds and aggregate all chunks."
                ),
            }
            for split in ("train", "dev")
        },
        "examples": examples_by_split,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tsv", type=Path, required=True)
    parser.add_argument("--dev-tsv", type=Path, required=True)
    parser.add_argument("--cmudict", type=Path, required=True)
    parser.add_argument("--cmudict-license", type=Path, required=True)
    parser.add_argument("--source-receipt", type=Path, required=True)
    parser.add_argument("--train-audio-receipt", type=Path, required=True)
    parser.add_argument("--dev-audio-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    receipt = json.loads(args.source_receipt.read_text(encoding="utf-8"))
    if receipt.get("dataset") != DATASET or receipt.get("revision") != REVISION:
        raise ValueError("FLEURS source receipt does not match the pinned revision")
    for split, path in (("train", args.train_tsv), ("dev", args.dev_tsv)):
        digest = sha256_file(path)
        if digest != FLEURS_TSV_SHA256[split]:
            raise ValueError(f"{split} TSV hash differs from pinned FLEURS content")
        receipt_digest = receipt.get("downloaded_files", {}).get(f"{split}.tsv", {}).get("sha256")
        if receipt_digest != digest:
            raise ValueError(f"{split} TSV hash differs from source receipt")
    audio_receipts = {}
    for split, path in (
        ("train", args.train_audio_receipt),
        ("dev", args.dev_audio_receipt),
    ):
        audio_receipt_sha256 = sha256_file(path)
        if audio_receipt_sha256 != FLEURS_AUDIO_RECEIPT_SHA256[split]:
            raise ValueError(f"{split} audio integrity receipt hash is not the audited version")
        audio_receipt = json.loads(path.read_text(encoding="utf-8"))
        archive = FLEURS_ARCHIVES[split]
        if (
            audio_receipt.get("dataset") != DATASET
            or audio_receipt.get("revision") != REVISION
            or audio_receipt.get("split") != split
            or audio_receipt.get("archive_sha256") != archive["sha256"]
            or audio_receipt.get("archive_bytes") != archive["bytes"]
            or audio_receipt.get("metadata_tsv_sha256") != FLEURS_AUDIO_METADATA_SHA256[split]
            or audio_receipt.get("missing_or_extra_members") != 0
            or audio_receipt.get("wav_members") != audio_receipt.get("audio_rows")
            or audio_receipt.get("waveform_samples_decoded") is not True
            or audio_receipt.get("waveform_summary", {}).get("clips_with_nonfinite_samples") != 0
            or audio_receipt.get("waveform_summary", {}).get("clips_with_only_zero_samples") != 0
            or audio_receipt.get("test_split_downloaded_or_read") is not False
        ):
            raise ValueError(f"{split} audio integrity receipt failed pinned checks")
        audio_receipts[split] = audio_receipt_sha256
    cmudict_digest = sha256_file(args.cmudict)
    license_digest = sha256_file(args.cmudict_license)
    if cmudict_digest != CMUDICT_SHA256 or license_digest != CMUDICT_LICENSE_SHA256:
        raise ValueError("CMUdict data or license hash differs from pinned LibriSpeech audit")
    result = build_manifest(
        read_tsv(args.train_tsv),
        read_tsv(args.dev_tsv),
        parse_cmudict(args.cmudict.read_text(encoding="latin-1")),
        seed=args.seed,
    )
    result["source_hashes"] = {
        "train_tsv_sha256": sha256_file(args.train_tsv),
        "dev_tsv_sha256": sha256_file(args.dev_tsv),
        "cmudict_sha256": cmudict_digest,
        "cmudict_license_sha256": license_digest,
        "source_receipt_sha256": sha256_file(args.source_receipt),
        "train_audio_integrity_receipt_sha256": audio_receipts["train"],
        "dev_audio_integrity_receipt_sha256": audio_receipts["dev"],
    }
    result["canonical_manifest_sha256"] = hashlib.sha256(
        json.dumps(result, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "train_groups": result["group_counts"]["eligible_groups"]["train"],
                "dev_groups": result["group_counts"]["eligible_groups"]["dev"],
                "train_audio_examples": result["group_counts"]["audio_examples"]["train"],
                "dev_audio_examples": result["group_counts"]["audio_examples"]["dev"],
                "hardness_summary": result["hardness_summary"],
                "canonical_manifest_sha256": result["canonical_manifest_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
