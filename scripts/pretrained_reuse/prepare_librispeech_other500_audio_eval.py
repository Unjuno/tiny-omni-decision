"""Extract a pinned small LibriSpeech cohort and freeze paired-choice inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import tarfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from scripts.pretrained_reuse.download_librispeech_other500_archive import (
    ARCHIVE_BYTES,
    ARCHIVE_MD5,
)
from tiny_omni_decision.audio_hard_negatives import (
    TranscriptRecord,
    make_transcript_record,
    multiset_dice_similarity,
    normalize_transcript,
    parse_cmudict,
    phoneme_sequence_similarity,
    vocabulary_jaccard,
)

EXPECTED_SELECTED_CHAPTERS = 359
EXPECTED_SELECTED_ROWS = 18_396
EXPECTED_QUERY_COUNT = 352
SEED = 17
SAMPLE_RE = re.compile(r"^(\d+)-(\d+)-(\d+)\.flac$")
QUESTION = "Which exact transcript matches the spoken audio?"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_digests(path: Path) -> tuple[str, str]:
    digest = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
            sha256.update(block)
    return digest.hexdigest(), sha256.hexdigest()


def _stable_seed(seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _metric_values(target: TranscriptRecord, candidate: TranscriptRecord) -> dict[str, float | int]:
    target_length = max(1, len(normalize_transcript(target.text)))
    candidate_length = len(normalize_transcript(candidate.text))
    return {
        "phoneme_similarity": phoneme_sequence_similarity(target.phonemes, candidate.phonemes),
        "phoneme_bigram_dice": multiset_dice_similarity(target.phonemes, candidate.phonemes),
        "vocabulary_jaccard": vocabulary_jaccard(target.words, candidate.words),
        "word_count_delta": abs(len(target.words) - len(candidate.words)),
        "character_length_ratio": min(target_length, candidate_length)
        / max(target_length, candidate_length),
    }


def build_paired_examples(
    records: list[TranscriptRecord],
    target_audio: dict[str, dict[str, Any]],
    queries: list[dict[str, Any]],
    *,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Build fixed hard/random choices with global no-reuse donor accounting."""
    record_by_id = {record.sample_id: record for record in records}
    if len(record_by_id) != len(records):
        raise ValueError("transcript record IDs must be unique")
    query_ids = [str(query["target_id"]) for query in queries]
    if len(set(query_ids)) != len(query_ids) or set(query_ids) - set(target_audio):
        raise ValueError("query targets must be unique and have verified audio")
    all_target_ids = set(query_ids)
    all_hard_donor_ids = {
        str(sample_id)
        for query in queries
        for sample_id in query["option_ids"]
        if str(sample_id) != str(query["target_id"])
    }
    if len(all_hard_donor_ids) != 3 * len(queries) or all_target_ids & all_hard_donor_ids:
        raise ValueError("hard distractors must be unique and exclude every target")
    if (all_target_ids | all_hard_donor_ids) - set(record_by_id):
        raise ValueError("target or hard-distractor transcript is missing")

    random_pool = [
        record
        for record in sorted(records, key=lambda item: item.sample_id)
        if record.sample_id not in all_target_ids | all_hard_donor_ids
    ]
    used_random_ids: set[str] = set()
    examples = []
    for query in queries:
        target_id = str(query["target_id"])
        target = record_by_id[target_id]
        correct_index = int(query["correct_index"])
        hard_option_ids = [str(sample_id) for sample_id in query["option_ids"]]
        if len(hard_option_ids) != 4 or hard_option_ids[correct_index] != target_id:
            raise ValueError("preflight hard-option order does not match the target index")
        hard_donors = [
            record_by_id[sample_id] for sample_id in hard_option_ids if sample_id != target_id
        ]
        hard_by_id = {str(item["sample_id"]): item for item in query["distractor_metrics"]}
        if set(hard_by_id) != {record.sample_id for record in hard_donors}:
            raise ValueError("hard-distractor metrics do not match the selected option IDs")
        for donor in hard_donors:
            if donor.speaker_id == target.speaker_id or donor.chapter_id == target.chapter_id:
                raise ValueError("hard distractor shares the target speaker or chapter")
            actual = _metric_values(target, donor)
            for key in (
                "phoneme_similarity",
                "vocabulary_jaccard",
                "word_count_delta",
                "character_length_ratio",
            ):
                if abs(float(hard_by_id[donor.sample_id][key]) - float(actual[key])) > 1e-12:
                    raise ValueError(
                        "metadata-mirror hard-negative score disagrees with source transcript"
                    )

        rng = random.Random(_stable_seed(seed, target_id))
        available = [
            record
            for record in random_pool
            if record.sample_id not in used_random_ids
            and record.speaker_id != target.speaker_id
            and record.chapter_id != target.chapter_id
        ]
        rng.shuffle(available)
        random_donors = available[:3]
        if len(random_donors) != 3:
            raise ValueError("not enough globally unique random distractors")
        used_random_ids.update(record.sample_id for record in random_donors)
        random_options = [record.text for record in random_donors]
        random_options.insert(correct_index, target.text)
        hard_options = [record_by_id[sample_id].text for sample_id in hard_option_ids]
        if len(set(random_options)) != 4 or len(set(hard_options)) != 4:
            raise ValueError("choice options must be unique within each condition")

        distractors_by_condition = {
            "hard_distractors": [
                {"sample_id": item.sample_id, **_metric_values(target, item)}
                for item in hard_donors
            ],
            "random_distractors": [
                {"sample_id": item.sample_id, **_metric_values(target, item)}
                for item in random_donors
            ],
        }
        examples.append(
            {
                "id": target_id,
                "speaker_id": target.speaker_id,
                "chapter_id": target.chapter_id,
                "text": target.text,
                "audio_path": str(target_audio[target_id]["relative_path"]),
                "audio_sha256": str(target_audio[target_id]["sha256"]),
                "duration_seconds": float(target_audio[target_id]["duration_seconds"]),
                "question": QUESTION,
                "target_index": correct_index,
                "options_by_condition": {
                    "random_distractors": random_options,
                    "hard_distractors": hard_options,
                },
                "distractors_by_condition": distractors_by_condition,
            }
        )
    if len(used_random_ids) != 3 * len(queries):
        raise ValueError("random distractors were reused across examples")
    return examples


def _selected_metadata(
    metadata_path: Path, selected_by_chapter: dict[str, dict[str, Any]]
) -> tuple[dict[str, str], dict[str, float]]:
    import pyarrow.parquet as pq

    parquet = pq.read_table(
        metadata_path, columns=["path", "duration", "transcript", "split", "license"]
    )
    expected: dict[str, str] = {}
    durations: dict[str, float] = {}
    for row in parquet.to_pylist():
        sample_id = str(row["path"] or "")
        match = SAMPLE_RE.fullmatch(sample_id)
        if not match:
            continue
        speaker_id, chapter_id, _ = match.groups()
        selected = selected_by_chapter.get(chapter_id)
        if selected is None:
            continue
        if row["split"] != "train" or row["license"] != "CC-BY-4.0":
            raise ValueError("unexpected selected metadata split or license")
        if str(selected["reader_id"]) != speaker_id:
            raise ValueError("metadata speaker identity disagrees with frozen chapter groups")
        normalized = normalize_transcript(str(row["transcript"] or ""))
        if not normalized or sample_id in expected:
            raise ValueError("selected metadata contains empty or duplicate transcript IDs")
        expected[sample_id] = normalized
        durations[sample_id] = float(row["duration"])
    if len(expected) != EXPECTED_SELECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_SELECTED_ROWS} selected rows, got {len(expected)}")
    return expected, durations


def _extract_selected_media(
    archive_path: Path,
    destination_root: Path,
    selected_by_chapter: dict[str, dict[str, Any]],
    target_ids: set[str],
) -> dict[str, Path]:
    wanted_transcripts: dict[str, str] = {}
    for chapter_id, row in selected_by_chapter.items():
        speaker_id = str(row["reader_id"])
        name = (
            f"LibriSpeech/train-other-500/{speaker_id}/{chapter_id}/"
            f"{speaker_id}-{chapter_id}.trans.txt"
        )
        wanted_transcripts[name] = name
    target_members = {}
    for sample_id in target_ids:
        match = SAMPLE_RE.fullmatch(sample_id)
        if not match:
            raise ValueError(f"invalid selected target ID: {sample_id}")
        speaker_id, chapter_id, _ = match.groups()
        if chapter_id not in selected_by_chapter:
            raise ValueError("target chapter is outside the frozen selected groups")
        target_members[f"LibriSpeech/train-other-500/{speaker_id}/{chapter_id}/{sample_id}"] = (
            sample_id
        )
    wanted = set(wanted_transcripts) | set(target_members)
    extracted_audio: dict[str, Path] = {}
    extracted_transcripts: set[str] = set()
    with archive_path.open("rb") as source, tarfile.open(fileobj=source, mode="r|gz") as archive:
        for member in archive:
            member_name = member.name.removeprefix("./")
            if member_name not in wanted:
                continue
            parts = PurePosixPath(member_name).parts
            if (
                len(parts) != 5
                or parts[0] != "LibriSpeech"
                or parts[1] != "train-other-500"
                or ".." in parts
                or not member.isfile()
            ):
                raise ValueError(f"unexpected selected tar member: {member.name}")
            if member_name in wanted_transcripts:
                relative = Path("source-transcripts") / f"{parts[3]}-{parts[2]}.trans.txt"
                destination = destination_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                source_member = archive.extractfile(member)
                if source_member is None:
                    raise ValueError(f"cannot read source transcript: {member.name}")
                with source_member, destination.open("xb") as output:
                    shutil.copyfileobj(source_member, output)
                extracted_transcripts.add(member_name)
            else:
                sample_id = target_members[member_name]
                relative = Path("audio") / sample_id
                destination = destination_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                source_member = archive.extractfile(member)
                if source_member is None:
                    raise ValueError(f"cannot read target audio: {member.name}")
                digest = hashlib.sha256()
                with source_member, destination.open("xb") as output:
                    while block := source_member.read(1024 * 1024):
                        output.write(block)
                        digest.update(block)
                extracted_audio[sample_id] = destination
    if extracted_transcripts != set(wanted_transcripts):
        missing = sorted(set(wanted_transcripts) - extracted_transcripts)
        raise ValueError(f"official archive is missing {len(missing)} selected transcript files")
    if set(extracted_audio) != target_ids:
        missing = sorted(target_ids - set(extracted_audio))
        raise ValueError(f"official archive is missing {len(missing)} target clips")
    return extracted_audio


def prepare_evaluation(
    *,
    archive_path: Path,
    receipt_path: Path,
    metadata_path: Path,
    selected_groups_path: Path,
    queries_path: Path,
    cmudict_path: Path,
    cmudict_license_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError("output directory must be new")
    partial_dir = output_dir.with_name(output_dir.name + ".partial")
    if partial_dir.exists():
        raise FileExistsError("partial output exists; preserve it and select a new attempt")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (
        receipt.get("official_md5") != ARCHIVE_MD5
        or receipt.get("archive_bytes") != ARCHIVE_BYTES
        or Path(receipt.get("archive_path", "")).resolve() != archive_path.resolve()
    ):
        raise ValueError("archive receipt does not match the pinned official source")
    if archive_path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("official archive size differs from the pinned value")
    archive_md5, archive_sha = archive_digests(archive_path)
    if archive_sha != receipt.get("sha256"):
        raise ValueError("archive SHA-256 differs from the verified download receipt")
    if archive_md5 != ARCHIVE_MD5:
        raise ValueError("OpenSLR official archive MD5 mismatch")

    selected_rows = json.loads(selected_groups_path.read_text(encoding="utf-8"))
    selected_by_chapter = {str(row["chapter_id"]): row for row in selected_rows}
    if len(selected_by_chapter) != EXPECTED_SELECTED_CHAPTERS or len(selected_rows) != len(
        selected_by_chapter
    ):
        raise ValueError("selected chapter groups differ from the pinned 359-row corpus")
    for field in ("reader_id", "project_id", "book_id", "normalized_project_title"):
        values = [str(row.get(field, "")).strip() for row in selected_rows]
        if any(not value for value in values) or len(set(values)) != len(values):
            raise ValueError(f"selected source groups overlap or lack identity: {field}")
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    if len(queries) != EXPECTED_QUERY_COUNT:
        raise ValueError("hard-choice query count differs from the frozen preflight")
    target_ids = {str(query["target_id"]) for query in queries}
    if len(target_ids) != EXPECTED_QUERY_COUNT:
        raise ValueError("hard-choice target IDs must be unique")
    selected_chapters = set(selected_by_chapter)
    for query in queries:
        target_id = str(query["target_id"])
        match = SAMPLE_RE.fullmatch(target_id)
        if match is None or match.group(2) not in selected_chapters:
            raise ValueError("target asset is outside the frozen selected source groups")
    expected_transcripts, expected_durations = _selected_metadata(
        metadata_path, selected_by_chapter
    )
    cmudict_sha = sha256_file(cmudict_path)
    cmudict_license_sha = sha256_file(cmudict_license_path)
    if cmudict_sha != "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22":
        raise ValueError("CMUdict SHA-256 mismatch")
    if cmudict_license_sha != "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a":
        raise ValueError("CMUdict license SHA-256 mismatch")

    partial_dir.mkdir(parents=True)
    audio_paths = _extract_selected_media(
        archive_path, partial_dir, selected_by_chapter, target_ids
    )
    official_transcripts: dict[str, str] = {}
    for transcript_path in sorted((partial_dir / "source-transcripts").glob("*.trans.txt")):
        for line in transcript_path.read_text(encoding="utf-8").splitlines():
            sample_id, separator, text = line.partition(" ")
            if not separator or not text.strip():
                raise ValueError(f"malformed official transcript row in {transcript_path.name}")
            sample_id = sample_id + ".flac"
            if sample_id in official_transcripts:
                raise ValueError("duplicate utterance ID in official chapter transcripts")
            official_transcripts[sample_id] = normalize_transcript(text)
    if official_transcripts != expected_transcripts:
        missing = set(expected_transcripts) - set(official_transcripts)
        extra = set(official_transcripts) - set(expected_transcripts)
        changed = {
            sample_id
            for sample_id in set(expected_transcripts) & set(official_transcripts)
            if expected_transcripts[sample_id] != official_transcripts[sample_id]
        }
        raise ValueError(
            "mirror transcript equivalence failed: "
            f"missing={len(missing)} extra={len(extra)} changed={len(changed)}"
        )

    pronunciations = parse_cmudict(cmudict_path.read_text(encoding="latin-1"))
    records: list[TranscriptRecord] = []
    for sample_id, text in sorted(official_transcripts.items()):
        speaker_id, chapter_id, _ = sample_id.removesuffix(".flac").split("-")
        record = make_transcript_record(sample_id, speaker_id, chapter_id, text, pronunciations)
        if record is not None:
            records.append(record)
    record_ids = {record.sample_id for record in records}
    required_ids = target_ids | {
        str(sample_id) for query in queries for sample_id in query["option_ids"]
    }
    if required_ids - record_ids:
        raise ValueError("selected target or hard-option transcript is OOV in pinned CMUdict")

    target_audio: dict[str, dict[str, Any]] = {}
    duration_seconds = 0.0
    import av

    for sample_id, path in audio_paths.items():
        frames = 0
        with av.open(str(path)) as container:
            if len(container.streams.audio) != 1:
                raise ValueError(f"unexpected selected audio streams: {sample_id}")
            stream = container.streams.audio[0]
            for frame in container.decode(stream):
                if frame.sample_rate != 16_000 or frame.layout.nb_channels != 1:
                    raise ValueError(f"unexpected selected audio format: {sample_id}")
                frames += frame.samples
        if frames <= 0:
            raise ValueError(f"empty selected audio: {sample_id}")
        duration = frames / 16_000
        expected_duration = expected_durations[sample_id]
        if abs(duration - expected_duration) > 0.02:
            raise ValueError(f"audio duration differs from pinned metadata: {sample_id}")
        duration_seconds += duration
        target_audio[sample_id] = {
            "relative_path": f"audio/{sample_id}",
            "sha256": sha256_file(path),
            "duration_seconds": duration,
        }
    examples = build_paired_examples(records, target_audio, queries)
    if len(examples) != EXPECTED_QUERY_COUNT:
        raise ValueError("paired random/hard example count differs from 352")

    examples_path = partial_dir / "evaluation-examples.jsonl"
    examples_path.write_text(
        "".join(
            json.dumps(example, ensure_ascii=False, sort_keys=True) + "\n" for example in examples
        ),
        encoding="utf-8",
    )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "id": "librispeech-other500-audio-hardneg-20261209",
        "status": "MATERIALIZED_DEVELOPMENT_EVALUATION_CANDIDATE",
        "created_utc": datetime.now(UTC).isoformat(),
        "source": {
            "dataset": "OpenSLR SLR12 LibriSpeech train-other-500",
            "license": "CC BY 4.0",
            "archive_md5": ARCHIVE_MD5,
            "archive_sha256": archive_sha,
            "archive_bytes": ARCHIVE_BYTES,
            "metadata_sha256": sha256_file(metadata_path),
            "selected_groups_sha256": sha256_file(selected_groups_path),
            "query_preflight_sha256": sha256_file(queries_path),
            "cmudict_sha256": cmudict_sha,
            "cmudict_license_sha256": cmudict_license_sha,
        },
        "integrity": {
            "selected_chapters": len(selected_by_chapter),
            "selected_transcript_rows": len(expected_transcripts),
            "normalized_mirror_transcripts_equal_official": True,
            "target_audio_files": len(target_audio),
            "unique_target_speakers": len({row["speaker_id"] for row in examples}),
            "unique_target_chapters": len({row["chapter_id"] for row in examples}),
            "target_audio_duration_seconds": round(duration_seconds, 3),
            "target_audio_duration_hours": round(duration_seconds / 3600, 6),
            "target_audio_sha256_count": len({row["sha256"] for row in target_audio.values()}),
            "hard_distractor_transcripts_globally_unique": True,
            "random_distractor_transcripts_globally_unique": True,
            "random_distractors_exclude_target_and_hard_transcripts": True,
            "correct_option_position_shared_between_conditions": True,
            "target_count": len(examples),
        },
        "evaluation_examples": {
            "path": "evaluation-examples.jsonl",
            "sha256": sha256_file(examples_path),
            "bytes": examples_path.stat().st_size,
        },
        "scope": {
            "model_loaded": False,
            "inference_or_training": False,
            "gpu_used": False,
            "calibration_or_checkpoint_selection": False,
            "sealed_audit_accessed": False,
            "whisper_pretraining_exposure": "UNKNOWN",
        },
        "attribution": (
            "LibriSpeech ASR corpus, OpenSLR SLR12, CC BY 4.0; cite Panayotov et al., ICASSP 2015."
        ),
    }
    (partial_dir / "materialization-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    partial_dir.replace(output_dir)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "archive",
        "receipt",
        "metadata",
        "selected-groups",
        "queries",
        "cmudict",
        "cmudict-license",
        "output-dir",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = prepare_evaluation(
        archive_path=args.archive,
        receipt_path=args.receipt,
        metadata_path=args.metadata,
        selected_groups_path=args.selected_groups,
        queries_path=args.queries,
        cmudict_path=args.cmudict,
        cmudict_license_path=args.cmudict_license,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
