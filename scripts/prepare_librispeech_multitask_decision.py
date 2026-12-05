"""Build a speaker/content-disjoint LibriSpeech train/validation/audit task."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from tiny_omni_decision.audio_hard_negatives import (
    TranscriptRecord,
    find_hard_distractors,
    make_transcript_record,
    normalize_transcript,
    parse_cmudict,
)
from tiny_omni_decision.librispeech_splits import (
    assert_disjoint_splits,
    assign_speaker_splits,
    keep_one_normalized_target_per_text,
    keep_unique_media_assets,
)

SOURCE_ARCHIVE = "train-clean-100.tar.gz"
SOURCE_MD5 = "2a93770f6d5c6c964bc36631d331a522"
SOURCE_URL = "https://www.openslr.org/resources/12/train-clean-100.tar.gz"
SPLIT_NAME = "train-clean-100"
CMUDICT_REVISION = "74790861f652b15e4ac49015a90074ad62a27690"
CMUDICT_SHA256 = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
CMUDICT_LICENSE_SHA256 = "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cmudict", type=Path, required=True)
    parser.add_argument("--cmudict-license", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-targets", type=int, default=8192)
    parser.add_argument("--validation-targets", type=int, default=2048)
    parser.add_argument("--candidate-pool-size", type=int, default=4096)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _archive_hashes(path: Path) -> dict[str, str]:
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    return {"md5": md5.hexdigest(), "sha256": sha256.hexdigest()}


def load_train_rows(root: Path, cmudict_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        import av
    except ImportError as error:
        raise RuntimeError(
            "PyAV is required to inspect LibriSpeech audio; install the project's ml extra"
        ) from error

    corpus = root / "LibriSpeech" / SPLIT_NAME
    if not corpus.is_dir():
        raise FileNotFoundError(f"expected extracted split at {corpus}")
    pronunciations = parse_cmudict(cmudict_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    oov = malformed = duplicate_text = 0
    seen_text: set[str] = set()
    for transcript_path in sorted(corpus.rglob("*.trans.txt"), key=lambda path: path.as_posix()):
        for line in transcript_path.read_text(encoding="utf-8").splitlines():
            sample_id, separator, raw_text = line.partition(" ")
            if not separator or not raw_text.strip():
                malformed += 1
                continue
            parts = sample_id.split("-")
            if len(parts) != 3 or sample_id in seen_ids:
                malformed += 1
                continue
            seen_ids.add(sample_id)
            speaker_id, chapter_id, _ = parts
            media = transcript_path.parent / f"{sample_id}.flac"
            if not media.is_file():
                raise FileNotFoundError(media)
            with av.open(str(media)) as container:
                if len(container.streams.audio) != 1:
                    raise ValueError(f"expected one audio stream for {sample_id}")
                stream = container.streams.audio[0]
                sample_rate = stream.codec_context.sample_rate
                channels = stream.codec_context.channels
                duration = float(container.duration / av.time_base) if container.duration else 0.0
            if sample_rate != 16_000 or channels != 1 or duration <= 0:
                raise ValueError(
                    f"unexpected LibriSpeech audio format for {sample_id}: "
                    f"rate={sample_rate}, channels={channels}, duration={duration}"
                )
            record = make_transcript_record(
                sample_id, speaker_id, chapter_id, raw_text, pronunciations
            )
            if record is None:
                oov += 1
                continue
            normalized = normalize_transcript(record.text)
            duplicate_text += normalized in seen_text
            seen_text.add(normalized)
            rows.append(
                {
                    "sample_id": sample_id,
                    "speaker_id": speaker_id,
                    "chapter_id": chapter_id,
                    "text": record.text,
                    "normalized_text": normalized,
                    "phonemes": list(record.phonemes),
                    "media_path": media.relative_to(root).as_posix(),
                    "media_sha256": _sha256(media),
                    "duration_seconds": duration,
                }
            )
    if not rows:
        raise ValueError("no CMUdict-covered speech rows were found")
    return rows, {
        "transcript_files": len(list(corpus.rglob("*.trans.txt"))),
        "raw_unique_utterance_ids": len(seen_ids),
        "malformed_rows": malformed,
        "cmudict_oov_rows": oov,
        "duplicate_normalized_text_rows_before_split": duplicate_text,
        "phonemized_rows": len(rows),
        "unique_speakers": len({row["speaker_id"] for row in rows}),
        "unique_chapters": len({row["chapter_id"] for row in rows}),
        "unique_media_sha256": len({row["media_sha256"] for row in rows}),
    }


def _stable_order(seed: int, value: str) -> bytes:
    return hashlib.sha256(f"{seed}:{value}".encode()).digest()


def make_split_examples(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    target_limit: int,
    candidate_pool_limit: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(rows) < 10:
        raise ValueError("split has too few rows for independent hard-negative choices")
    by_id = {str(row["sample_id"]): row for row in rows}
    records = {
        sample_id: TranscriptRecord(
            sample_id=sample_id,
            speaker_id=str(row["speaker_id"]),
            chapter_id=str(row["chapter_id"]),
            text=str(row["text"]),
            words=tuple(str(row["text"]).split()),
            phonemes=tuple(str(phone) for phone in row["phonemes"]),
        )
        for sample_id, row in by_id.items()
    }
    ordered_ids = sorted(by_id, key=lambda sample_id: _stable_order(seed, sample_id))
    target_ids = ordered_ids[: min(target_limit, len(ordered_ids))]
    candidate_ids = ordered_ids[: min(candidate_pool_limit, len(ordered_ids))]
    candidates = [records[sample_id] for sample_id in candidate_ids]
    examples = []
    failed_hard = failed_random = 0
    for sample_id in target_ids:
        row = by_id[sample_id]
        target = records[sample_id]
        hard = find_hard_distractors(target, candidates, count=3)
        if len(hard) != 3:
            failed_hard += 1
            continue
        hard_ids = {item.sample_id for item in hard}
        random_pool = [
            candidate
            for candidate in candidates
            if candidate.sample_id != sample_id
            and candidate.speaker_id != target.speaker_id
            and candidate.chapter_id != target.chapter_id
            and normalize_transcript(candidate.text) != normalize_transcript(target.text)
            and candidate.sample_id not in hard_ids
        ]
        if len(random_pool) < 3:
            failed_random += 1
            continue
        rng = random.Random(int.from_bytes(_stable_order(seed, sample_id)[:8], "big"))
        random_distractors = rng.sample(random_pool, 3)
        target_index = rng.randrange(4)
        option_sets = {}
        choice_sample_ids = {}
        phoneme_sets = {}
        for name, distractors in (
            ("hard", hard),
            ("random", random_distractors),
        ):
            choice_ids = [str(record.sample_id) for record in distractors]
            choice_ids.insert(target_index, sample_id)
            choice_records = [records[choice_id] for choice_id in choice_ids]
            choices = [record.text for record in choice_records]
            if len(set(normalize_transcript(option) for option in choices)) != 4:
                raise ValueError(f"duplicate choice text for sample {sample_id}")
            option_sets[name] = choices
            choice_sample_ids[name] = choice_ids
            phoneme_sets[name] = [list(record.phonemes) for record in choice_records]
        examples.append(
            {
                "sample_id": sample_id,
                "speaker_id": str(row["speaker_id"]),
                "chapter_id": str(row["chapter_id"]),
                "target_text": str(row["text"]),
                "target_index": target_index,
                "media_path": str(row["media_path"]),
                "media_sha256": str(row["media_sha256"]),
                "duration_seconds": float(row["duration_seconds"]),
                "target_phonemes": list(row["phonemes"]),
                "options_by_condition": option_sets,
                "choice_sample_ids_by_condition": choice_sample_ids,
                "phonemes_by_condition": phoneme_sets,
            }
        )
    if not examples:
        raise ValueError("no examples have both hard and random distractor sets")
    return examples, {
        "eligible_target_rows": len(target_ids),
        "examples_with_both_conditions": len(examples),
        "excluded_insufficient_hard_distractors": failed_hard,
        "excluded_insufficient_random_distractors": failed_random,
        "unique_speakers_in_examples": len({example["speaker_id"] for example in examples}),
        "unique_chapters_in_examples": len({example["chapter_id"] for example in examples}),
        "unique_media_assets_in_examples": len({example["media_sha256"] for example in examples}),
        "realized_hard_random_option_pairs": len(examples),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def main() -> None:
    args = _args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output}")
    archive = args.archive.resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    archive_hashes = _archive_hashes(archive)
    if archive_hashes["md5"] != SOURCE_MD5:
        raise ValueError(
            "train-clean-100 archive is missing or does not match official OpenSLR MD5"
        )
    if _sha256(args.cmudict) != CMUDICT_SHA256:
        raise ValueError("CMUdict SHA-256 does not match the pinned revision")
    if _sha256(args.cmudict_license) != CMUDICT_LICENSE_SHA256:
        raise ValueError("CMUdict license file does not match the pinned license receipt")
    if min(args.train_targets, args.validation_targets, args.candidate_pool_size) < 1:
        raise ValueError("target and candidate-pool limits must be positive")
    rows, source_counts = load_train_rows(args.dataset_root.resolve(), args.cmudict.resolve())
    speakers = assign_speaker_splits((str(row["speaker_id"]) for row in rows), seed=args.seed)
    for row in rows:
        row["split"] = speakers[str(row["speaker_id"])]
    rows, duplicates_removed = keep_one_normalized_target_per_text(rows, seed=args.seed)
    rows, duplicate_media_removed = keep_unique_media_assets(rows, seed=args.seed)
    assert_disjoint_splits(rows)
    by_split = {
        name: [row for row in rows if row["split"] == name]
        for name in ("train", "validation", "sealed_audit")
    }
    train, train_counts = make_split_examples(
        by_split["train"], seed=args.seed, target_limit=args.train_targets,
        candidate_pool_limit=args.candidate_pool_size,
    )
    validation, validation_counts = make_split_examples(
        by_split["validation"], seed=args.seed + 1, target_limit=args.validation_targets,
        candidate_pool_limit=max(args.candidate_pool_size, args.validation_targets),
    )
    # Do not build examples or read labels for sealed audit. Store only identity hashes.
    audit_ids = sorted(row["sample_id"] for row in by_split["sealed_audit"])
    audit_speakers = sorted({row["speaker_id"] for row in by_split["sealed_audit"]})
    audit_asset_hashes = sorted({row["media_sha256"] for row in by_split["sealed_audit"]})
    output.mkdir(parents=True, exist_ok=False)
    train_path = output / "train.jsonl"
    validation_path = output / "validation.jsonl"
    _write_jsonl(train_path, train)
    _write_jsonl(validation_path, validation)
    audit_manifest = {
        "source_split": SPLIT_NAME,
        "audit_id_count": len(audit_ids),
        "ordered_id_sha256": hashlib.sha256("\n".join(audit_ids).encode()).hexdigest(),
        "speaker_group_count": len(audit_speakers),
        "ordered_speaker_group_sha256": hashlib.sha256(
            "\n".join(audit_speakers).encode()
        ).hexdigest(),
        "asset_sha256_count": len(audit_asset_hashes),
        "ordered_asset_hash_sha256": hashlib.sha256(
            "\n".join(audit_asset_hashes).encode()
        ).hexdigest(),
        "loaded_for_training_or_validation": False,
    }
    _write_json(output / "sealed-audit-identity.json", audit_manifest)
    _write_json(
        output / "dataset-manifest.json",
        {
            "source": "OpenSLR SLR12 LibriSpeech train-clean-100",
            "source_url": SOURCE_URL,
            "source_license": "CC BY 4.0",
            "archive_filename": SOURCE_ARCHIVE,
            "archive_size_bytes": archive.stat().st_size,
            "archive_md5": archive_hashes["md5"],
            "archive_sha256": archive_hashes["sha256"],
            "cmudict_url": (
                "https://github.com/cmusphinx/cmudict/tree/" + CMUDICT_REVISION
            ),
            "cmudict_revision": CMUDICT_REVISION,
            "cmudict_sha256": CMUDICT_SHA256,
            "cmudict_license_sha256": CMUDICT_LICENSE_SHA256,
            "seed": args.seed,
            "train_jsonl_sha256": _sha256(train_path),
            "validation_jsonl_sha256": _sha256(validation_path),
            "speaker_group_split": {
                name: sum(value == name for value in speakers.values())
                for name in ("train", "validation", "sealed_audit")
            },
            "normalized_duplicate_targets_removed": duplicates_removed,
            "duplicate_media_assets_removed": duplicate_media_removed,
            "integrity_gates": {
                "speaker_disjoint": True,
                "normalized_target_disjoint": True,
                "media_sha256_disjoint": True,
                "hard_and_random_candidates_from_same_split": True,
                "sealed_audit_examples_loaded": False,
            },
            "source_counts": source_counts,
            "split_row_counts": {name: len(part) for name, part in by_split.items()},
            "train_examples": train_counts,
            "validation_examples": validation_counts,
            "sealed_audit_identity": audit_manifest,
        },
    )


if __name__ == "__main__":
    main()
