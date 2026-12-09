"""Audit materialized LibriSpeech choice rows against extracted source transcripts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from tiny_omni_decision.audio_hard_negatives import normalize_transcript


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_source_transcripts(root: Path) -> dict[str, str]:
    transcripts: dict[str, str] = {}
    for path in sorted((root / "source-transcripts").glob("*.trans.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            sample_id, separator, text = line.partition(" ")
            if not separator or not text.strip():
                raise ValueError(f"malformed source transcript row in {path.name}")
            key = f"{sample_id}.flac"
            if key in transcripts:
                raise ValueError(f"duplicate source transcript ID: {key}")
            transcripts[key] = normalize_transcript(text)
    return transcripts


def _identity(sample_id: str) -> tuple[str, str]:
    parts = sample_id.removesuffix(".flac").split("-")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"invalid LibriSpeech sample ID: {sample_id}")
    return parts[0], parts[1]


def audit_examples(
    rows: list[dict[str, Any]], transcripts: dict[str, str]
) -> dict[str, Any]:
    if not rows:
        raise ValueError("evaluation cohort must not be empty")
    row_ids = [str(row["id"]) for row in rows]
    if len(set(row_ids)) != len(rows):
        raise ValueError("target IDs must be unique")
    target_texts = [normalize_transcript(str(row["text"])) for row in rows]
    if len(set(target_texts)) != len(rows):
        raise ValueError("normalized target transcripts must be unique")

    target_speakers: set[str] = set()
    target_chapters: set[str] = set()
    donor_ids_by_condition: dict[str, list[str]] = {
        "hard_distractors": [],
        "random_distractors": [],
    }
    donor_texts_by_condition: dict[str, list[str]] = {
        "hard_distractors": [],
        "random_distractors": [],
    }
    duplicate_option_rows: Counter[str] = Counter()
    source_mismatches: Counter[str] = Counter()
    same_target_group_donors: Counter[str] = Counter()
    paired_target_position_mismatches = 0

    for row in rows:
        sample_id = str(row["id"])
        speaker_id, chapter_id = _identity(sample_id)
        if str(row["speaker_id"]) != speaker_id or str(row["chapter_id"]) != chapter_id:
            raise ValueError(f"target metadata disagrees with its ID: {sample_id}")
        target_speakers.add(speaker_id)
        target_chapters.add(chapter_id)
        target_index = int(row["target_index"])
        if not 0 <= target_index < 4:
            raise ValueError(f"invalid target index: {sample_id}")

        options_by_condition = row["options_by_condition"]
        if options_by_condition["hard_distractors"][target_index] != row["text"] or (
            options_by_condition["random_distractors"][target_index] != row["text"]
        ):
            raise ValueError(f"target option moved between conditions: {sample_id}")

        for condition in donor_ids_by_condition:
            options = [normalize_transcript(str(text)) for text in options_by_condition[condition]]
            donors = row["distractors_by_condition"][condition]
            if len(options) != 4 or len(donors) != 3:
                raise ValueError(f"expected four options and three donors: {sample_id}/{condition}")
            if len(set(options)) != 4:
                duplicate_option_rows[condition] += 1

            option_ids: list[str] = []
            donor_index = 0
            for option_index in range(4):
                if option_index == target_index:
                    option_ids.append(sample_id)
                else:
                    donor_id = str(donors[donor_index]["sample_id"])
                    donor_index += 1
                    option_ids.append(donor_id)
                    donor_ids_by_condition[condition].append(donor_id)
                    donor_texts_by_condition[condition].append(options[option_index])
                    donor_speaker, donor_chapter = _identity(donor_id)
                    if donor_speaker == speaker_id or donor_chapter == chapter_id:
                        same_target_group_donors[condition] += 1
                source_text = transcripts.get(option_ids[-1])
                if source_text != options[option_index]:
                    source_mismatches[condition] += 1

        if (
            options_by_condition["hard_distractors"][target_index]
            != options_by_condition["random_distractors"][target_index]
        ):
            paired_target_position_mismatches += 1

    for condition in donor_ids_by_condition:
        donor_ids = donor_ids_by_condition[condition]
        donor_texts = donor_texts_by_condition[condition]
        if len(set(donor_ids)) != len(donor_ids):
            raise ValueError(f"donor sample IDs are reused in {condition}")
        if len(set(donor_texts)) != len(donor_texts):
            raise ValueError(f"normalized donor transcripts are reused in {condition}")
        if set(donor_ids) & set(row_ids) or set(donor_texts) & set(target_texts):
            raise ValueError(f"target and donor pools overlap in {condition}")
        if duplicate_option_rows[condition] or source_mismatches[condition]:
            raise ValueError(f"choice content integrity failed in {condition}")
        if same_target_group_donors[condition]:
            raise ValueError(f"target speaker/chapter reused by a donor in {condition}")

    if set(donor_ids_by_condition["hard_distractors"]) & set(
        donor_ids_by_condition["random_distractors"]
    ):
        raise ValueError("hard and random donor IDs overlap")
    if set(donor_texts_by_condition["hard_distractors"]) & set(
        donor_texts_by_condition["random_distractors"]
    ):
        raise ValueError("hard and random normalized donor transcripts overlap")

    if len(target_speakers) != len(rows) or len(target_chapters) != len(rows):
        raise ValueError("target speakers and chapters must each be unique")
    if paired_target_position_mismatches:
        raise ValueError("paired conditions must preserve the same target option position")

    return {
        "count": len(rows),
        "unique_target_speakers": len(target_speakers),
        "unique_target_chapters": len(target_chapters),
        "normalized_target_transcripts": len(set(target_texts)),
        "conditions": {
            condition: {
                "donor_rows": len(donor_ids_by_condition[condition]),
                "unique_donor_ids": len(set(donor_ids_by_condition[condition])),
                "unique_normalized_donor_transcripts": len(
                    set(donor_texts_by_condition[condition])
                ),
                "normalized_duplicate_option_rows": duplicate_option_rows[condition],
                "source_transcript_mismatches": source_mismatches[condition],
                "same_target_speaker_or_chapter_donors": same_target_group_donors[condition],
            }
            for condition in donor_ids_by_condition
        },
        "hard_random_target_position_mismatches": paired_target_position_mismatches,
    }


def audit_dataset(dataset_dir: Path) -> dict[str, Any]:
    examples_path = dataset_dir / "evaluation-examples.jsonl"
    rows = [
        json.loads(line)
        for line in examples_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    transcripts = read_source_transcripts(dataset_dir)
    result = audit_examples(rows, transcripts)
    result["evaluation_examples_sha256"] = sha256_file(examples_path)
    result["source_transcript_file_count"] = len(
        list((dataset_dir / "source-transcripts").glob("*.trans.txt"))
    )
    source_hash_rows = []
    for path in sorted((dataset_dir / "source-transcripts").glob("*.trans.txt")):
        source_hash_rows.append(f"{path.name}\0{sha256_file(path)}\n")
    result["source_transcript_inventory_sha256"] = hashlib.sha256(
        "".join(source_hash_rows).encode("utf-8")
    ).hexdigest()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("audit output must be a new file")
    result = audit_dataset(args.dataset_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
