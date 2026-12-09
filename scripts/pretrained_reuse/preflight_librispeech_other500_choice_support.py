"""Preflight hard four-choice transcript support without loading audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tiny_omni_decision.audio_hard_negatives import (
    TranscriptRecord,
    find_hard_distractors,
    make_transcript_record,
    normalize_transcript,
    parse_cmudict,
)

EXPECTED = {
    "metadata": "fed5e27a884bd218834e02d4bd646a63f6fe998842203b1429676f6b18abe42a",
    "readme": "a9c3e734b269441e037a40c98875f97c322d4261d3b17e438dcbae65547f0961",
    "chapters": "2e9db25c250a143b031ca003180acfce84b364e31fbc79250e306303e6f25306",
    "selected_groups": "c7ceed9f7214ddd3711abe73f01f9088812f9b1d4fbaae29c699cb3999295371",
    "cmudict": "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
    "cmudict_license": "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a",
}
SEED = 17
SAMPLE_ID_RE = re.compile(r"^(\d+)-(\d+)-(\d+)\.flac$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_rank(sample_id: str, seed: int = SEED) -> str:
    return hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()


def choose_targets(records: list[TranscriptRecord], *, seed: int = SEED) -> list[TranscriptRecord]:
    by_chapter: dict[str, list[TranscriptRecord]] = defaultdict(list)
    for record in records:
        if 4 <= len(record.words) <= 25:
            by_chapter[record.chapter_id].append(record)
    targets = []
    for chapter_id in sorted(by_chapter):
        targets.append(
            min(by_chapter[chapter_id], key=lambda row: stable_rank(row.sample_id, seed))
        )
    return targets


def assign_unique_choice_sets(
    targets: list[TranscriptRecord],
    candidates: list[TranscriptRecord],
    *,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    target_ids = {row.sample_id for row in targets}
    if len(target_ids) != len(targets):
        raise ValueError("target sample IDs must be unique")
    donor_pool = [row for row in candidates if row.sample_id not in target_ids]
    used_donor_ids: set[str] = set()
    queries: list[dict[str, Any]] = []
    excluded_no_three = 0
    for target in sorted(targets, key=lambda row: stable_rank(row.sample_id, seed)):
        matches = find_hard_distractors(target, donor_pool, count=len(donor_pool))
        available = [match for match in matches if match.sample_id not in used_donor_ids]
        if len(available) < 3:
            excluded_no_three += 1
            continue
        donors = available[:3]
        used_donor_ids.update(match.sample_id for match in donors)
        options = [target.sample_id, *(match.sample_id for match in donors)]
        rng = random.Random(int(stable_rank(target.sample_id, seed)[:16], 16))
        rng.shuffle(options)
        queries.append(
            {
                "target_id": target.sample_id,
                "chapter_id": target.chapter_id,
                "speaker_id": target.speaker_id,
                "option_ids": options,
                "correct_index": options.index(target.sample_id),
                "distractor_metrics": [
                    {
                        "sample_id": match.sample_id,
                        "phoneme_similarity": match.phoneme_similarity,
                        "vocabulary_jaccard": match.vocabulary_jaccard,
                        "word_count_delta": match.word_count_delta,
                        "character_length_ratio": match.character_length_ratio,
                    }
                    for match in donors
                ],
            }
        )
    return queries, {
        "target_chapters": len(targets),
        "query_sets_with_three_unique_hard_distractors": len(queries),
        "excluded_targets_after_global_donor_uniqueness": excluded_no_three,
        "unique_donor_transcripts_used": len(used_donor_ids),
    }


def audit_support(
    *,
    metadata_path: Path,
    readme_path: Path,
    chapters_path: Path,
    selected_groups_path: Path,
    cmudict_path: Path,
    cmudict_license_path: Path,
    output_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if output_dir.exists():
        raise FileExistsError(
            "output directory must be new; existing artifacts are never overwritten"
        )
    paths = {
        "metadata": metadata_path,
        "readme": readme_path,
        "chapters": chapters_path,
        "selected_groups": selected_groups_path,
        "cmudict": cmudict_path,
        "cmudict_license": cmudict_license_path,
    }
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    for name, expected in EXPECTED.items():
        if hashes[name] != expected:
            raise ValueError(f"pinned {name} SHA-256 mismatch")

    import pyarrow.parquet as pq

    selected_rows = json.loads(selected_groups_path.read_text(encoding="utf-8"))
    selected_by_chapter = {str(row["chapter_id"]): row for row in selected_rows}
    if len(selected_by_chapter) != len(selected_rows) or len(selected_rows) != 359:
        raise ValueError("selected chapter identities are not the pinned 359 unique groups")
    with chapters_path.open(encoding="utf-8") as handle:
        chapter_lines = handle.read().splitlines()
    chapter_rows = {}
    for line in chapter_lines:
        if not line.strip() or line.lstrip().startswith(";"):
            continue
        values = [value.strip() for value in line.split("|")]
        if len(values) != 8 or not values[0].isdigit():
            continue
        chapter_rows[values[0]] = {"reader_id": values[1], "subset": values[3]}
    for chapter_id, selected in selected_by_chapter.items():
        source = chapter_rows.get(chapter_id)
        if not source or source["subset"] != "train-other-500":
            raise ValueError("selected chapter is absent from pinned train-other-500 metadata")
        if source["reader_id"] != str(selected["reader_id"]):
            raise ValueError("selected reader identity disagrees with CHAPTERS.TXT")

    parquet = pq.ParquetFile(metadata_path)
    expected_rows = parquet.metadata.num_rows
    table = parquet.read(columns=["path", "duration", "transcript", "split", "license"])
    if table.num_rows != expected_rows:
        raise ValueError("metadata parquet row count mismatch")
    rows = table.to_pylist()
    all_ids: set[str] = set()
    selected_records: list[TranscriptRecord] = []
    unique_selected_texts: set[str] = set()
    pronunciations = parse_cmudict(cmudict_path.read_text(encoding="utf-8"))
    raw_selected = 0
    malformed = 0
    transcript_counts: Counter[str] = Counter()
    selected_seconds = 0.0
    observed_selected_chapters: set[str] = set()
    for row in rows:
        if row["split"] != "train" or row["license"] != "CC-BY-4.0":
            raise ValueError("unexpected split/license in pinned source metadata")
        match = SAMPLE_ID_RE.fullmatch(row["path"] or "")
        if not match:
            malformed += 1
            continue
        speaker_id, chapter_id, _utterance_index = match.groups()
        sample_id = row["path"]
        if sample_id in all_ids:
            raise ValueError("duplicate utterance identity in source metadata")
        all_ids.add(sample_id)
        selected = selected_by_chapter.get(chapter_id)
        if selected is None:
            continue
        observed_selected_chapters.add(chapter_id)
        raw_selected += 1
        if speaker_id != str(selected["reader_id"]):
            raise ValueError("utterance speaker disagrees with selected chapter reader")
        if not isinstance(row["duration"], (int, float)) or row["duration"] <= 0:
            raise ValueError("selected utterance duration is invalid")
        selected_seconds += float(row["duration"])
        transcript = row["transcript"] or ""
        normalized = normalize_transcript(transcript)
        if not normalized:
            malformed += 1
            continue
        transcript_counts[normalized] += 1
        if normalized in unique_selected_texts:
            continue
        record = make_transcript_record(
            sample_id,
            speaker_id,
            chapter_id,
            transcript,
            pronunciations,
        )
        if record is not None:
            selected_records.append(record)
            unique_selected_texts.add(normalized)
    missing_chapters = set(selected_by_chapter) - observed_selected_chapters
    if missing_chapters:
        raise ValueError(
            f"pinned transcript metadata missing {len(missing_chapters)} selected chapters"
        )
    targets = choose_targets(selected_records)
    queries, choice_counts = assign_unique_choice_sets(targets, selected_records)
    targets_with_queries = {query["chapter_id"] for query in queries}
    duplicate_texts = sum(count - 1 for count in transcript_counts.values() if count > 1)
    similarity_values = [
        metric["phoneme_similarity"] for query in queries for metric in query["distractor_metrics"]
    ]
    jaccard_values = [
        metric["vocabulary_jaccard"] for query in queries for metric in query["distractor_metrics"]
    ]
    result = {
        "schema_version": 1,
        "id": "librispeech-other500-choice-support-20261209",
        "status": "METADATA_ONLY_HARD_CHOICE_SUPPORT_PREFLIGHT",
        "created_utc": datetime.now(UTC).isoformat(),
        "source": {
            "dataset_repo": "meetween/mumospee_librispeech",
            "dataset_revision": "8bc197e7c4ec1e080d7055addc67ae715387e271",
            "metadata_sha256": hashes["metadata"],
            "metadata_rows": expected_rows,
            "metadata_bytes": metadata_path.stat().st_size,
            "original_source": "OpenSLR SLR12 LibriSpeech train-other-500",
            "license": "CC BY 4.0 per pinned dataset card and OpenSLR",
            "cmudict_revision": "cmusphinx/cmudict@74790861f652b15e4ac49015a90074ad62a27690",
            "cmudict_sha256": hashes["cmudict"],
            "cmudict_license_sha256": hashes["cmudict_license"],
        },
        "method": {
            "seed": SEED,
            "selected_chapter_groups": len(selected_by_chapter),
            "task": "audio utterance to its exact transcript among 4 choices",
            "hard_negative_rule": (
                "different speaker/chapter; <=1 word-count difference; >=1 shared word; "
                ">=0.65 character-length ratio; rank by CMU phonemes, vocabulary, and length"
            ),
            "one_target_per_chapter": True,
            "donor_transcripts_reused_across_queries": False,
            "all_target_texts_excluded_from_donor_pool": True,
            "choice_order": "stable SHA-256 seeded shuffle per target",
        },
        "results": {
            "source_train_rows": expected_rows,
            "selected_chapter_utterance_rows": raw_selected,
            "selected_audio_duration_hours": round(selected_seconds / 3600, 6),
            "selected_rows_phonemizable_by_pinned_cmudict": len(selected_records),
            "selected_unique_normalized_transcripts": len(transcript_counts),
            "duplicate_transcript_rows": duplicate_texts,
            "malformed_rows": malformed,
            "candidate_target_chapters": choice_counts["target_chapters"],
            "choice_sets_after_unique_donor_assignment": choice_counts[
                "query_sets_with_three_unique_hard_distractors"
            ],
            "independent_chapters_with_choice_sets": len(targets_with_queries),
            "donor_texts_used": choice_counts["unique_donor_transcripts_used"],
            "mean_phoneme_similarity_of_distractors": (
                sum(similarity_values) / len(similarity_values) if similarity_values else None
            ),
            "mean_vocabulary_jaccard_of_distractors": (
                sum(jaccard_values) / len(jaccard_values) if jaccard_values else None
            ),
        },
        "scope": {
            "audio_payload_loaded": False,
            "audio_downloaded": False,
            "transcript_metadata_loaded": True,
            "model_loaded": False,
            "inference_or_training": False,
            "gpu_used": False,
            "sealed_audit_accessed": False,
        },
        "limitations": [
            "This checks hard-choice feasibility; it does not measure model quality.",
            (
                "The metadata mirror is derived; its pinned card attributes OpenSLR SLR12, "
                "but transcript equivalence to an official tarball remains unverified."
            ),
            (
                "Whisper Tiny pretraining exposure is UNKNOWN; future scores are not "
                "evidence of never-seen-audio generalization."
            ),
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "support-summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "choice-query-ids.json").write_text(
        json.dumps(queries, indent=2) + "\n", encoding="utf-8"
    )
    return result, queries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "metadata",
        "readme",
        "chapters",
        "selected-groups",
        "cmudict",
        "cmudict-license",
        "output-dir",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result, _ = audit_support(
        metadata_path=args.metadata,
        readme_path=args.readme,
        chapters_path=args.chapters,
        selected_groups_path=args.selected_groups,
        cmudict_path=args.cmudict,
        cmudict_license_path=args.cmudict_license,
        output_dir=args.output_dir,
    )
    print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()
