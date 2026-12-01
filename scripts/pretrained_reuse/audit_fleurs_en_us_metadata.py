"""Audit pinned FLEURS en_us train/dev metadata without reading audio or test data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

DATASET = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
EXPECTED_SHA256 = {
    "train": "3ccfc83672cc03a835143e325abb38b4163e3a21725bc1a7d1165bc309b95852",
    "dev": "9d57ee7e91e9d4c92edb39f6bbea668ef8dc2a3ff96eb510d5580b2ad05d17ec",
}
SAMPLE_RATE = 16_000
TSV_COLUMNS = (
    "sentence_id",
    "file_name",
    "raw_transcription",
    "transcription",
    "graphemes",
    "num_samples",
    "gender",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(value: str) -> str:
    return re.sub(r"[^\w]+", " ", value.casefold(), flags=re.UNICODE).strip()


def read_tsv(path: Path) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != len(TSV_COLUMNS):
                raise ValueError(
                    f"{path.name}:{line_number}: expected 7 headerless TSV fields, "
                    f"found {len(fields)}"
                )
            row = dict(zip(TSV_COLUMNS, fields, strict=True))
            if any(not str(row[key]).strip() for key in TSV_COLUMNS):
                raise ValueError(f"{path.name}:{line_number}: blank required metadata field")
            try:
                sentence_id = int(str(row["sentence_id"]))
                num_samples = int(str(row["num_samples"]))
            except ValueError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid integer field") from error
            if sentence_id < 0 or num_samples <= 0:
                raise ValueError(f"{path.name}:{line_number}: invalid ID or sample count")
            row["sentence_id"] = sentence_id
            row["num_samples"] = num_samples
            rows.append(row)
    if not rows:
        raise ValueError(f"{path.name}: no metadata rows")
    return rows


def _split_summary(rows: list[dict[str, str | int]]) -> dict:
    by_sentence: dict[int, list[dict[str, str | int]]] = defaultdict(list)
    for row in rows:
        by_sentence[int(row["sentence_id"])].append(row)

    def conflicting_sentence_count(field: str, *, normalized: bool = False) -> int:
        count = 0
        for group in by_sentence.values():
            values = {str(row[field]) for row in group}
            if normalized:
                values = {normalize_text(value) for value in values}
            count += len(values) > 1
        return count

    durations = sorted(int(row["num_samples"]) / SAMPLE_RATE for row in rows)
    gender_counts = Counter(str(row["gender"]).strip().casefold() for row in rows)
    per_sentence_rows = Counter(len(group) for group in by_sentence.values())
    long_rows_by_sentence = {
        sentence_id: [int(row["num_samples"]) > 30 * SAMPLE_RATE for row in group]
        for sentence_id, group in by_sentence.items()
    }
    sentence_ids = set(by_sentence)
    return {
        "audio_rows": len(rows),
        "unique_sentence_groups": len(by_sentence),
        "unique_audio_filenames": len({str(row["file_name"]) for row in rows}),
        "unique_normalized_transcriptions": len(
            {normalize_text(str(row["transcription"])) for row in rows}
        ),
        "duplicate_audio_filenames": len(rows)
        - len({str(row["file_name"]) for row in rows}),
        "sentence_groups_with_transcription_conflicts": conflicting_sentence_count(
            "transcription", normalized=True
        ),
        "sentence_groups_with_raw_transcription_conflicts": conflicting_sentence_count(
            "raw_transcription", normalized=True
        ),
        "sentence_groups_with_grapheme_conflicts": conflicting_sentence_count(
            "graphemes", normalized=True
        ),
        "sentence_id_min": min(by_sentence),
        "sentence_id_max": max(by_sentence),
        "missing_integer_ids_within_observed_id_range": (
            max(sentence_ids) - min(sentence_ids) + 1 - len(sentence_ids)
        ),
        "recordings_per_sentence_histogram": {
            str(key): value for key, value in sorted(per_sentence_rows.items())
        },
        "duration_seconds": {
            "total": round(sum(durations), 3),
            "median": round(durations[len(durations) // 2], 3),
            "p95_nearest_rank": round(durations[math.ceil(0.95 * len(durations)) - 1], 3),
            "max": round(max(durations), 3),
            "over_30_seconds": sum(duration > 30 for duration in durations),
            "over_40_seconds": sum(duration > 40 for duration in durations),
            "sentence_groups_with_any_clip_over_30_seconds": sum(
                any(flags) for flags in long_rows_by_sentence.values()
            ),
            "sentence_groups_with_only_clips_over_30_seconds": sum(
                all(flags) for flags in long_rows_by_sentence.values()
            ),
        },
        "gender_counts": dict(sorted(gender_counts.items())),
    }


def audit_metadata(train_rows: list[dict], dev_rows: list[dict]) -> dict:
    train = _split_summary(train_rows)
    dev = _split_summary(dev_rows)

    def values(rows: list[dict], key: str) -> set[str]:
        return {str(row[key]) for row in rows}

    train_sentence_ids = values(train_rows, "sentence_id")
    dev_sentence_ids = values(dev_rows, "sentence_id")
    train_filenames = values(train_rows, "file_name")
    dev_filenames = values(dev_rows, "file_name")
    train_texts = {normalize_text(str(row["transcription"])) for row in train_rows}
    dev_texts = {normalize_text(str(row["transcription"])) for row in dev_rows}

    return {
        "schema_version": 1,
        "dataset": DATASET,
        "revision": REVISION,
        "dataset_card_uri": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
        "upstream_text_source": "FLoRes-101 dev/devtest source sentences",
        "release_rights_evidence": {
            "fleurs_card_claim": "CC BY 4.0",
            "flores_101_primary_paper_claim": "CC BY 4.0",
            "disposition": "development_candidate_with_attribution",
            "note": (
                "The FLEURS card and the primary FLORES-101 paper both state CC BY 4.0. "
                "Preserve attribution and citation; this records source evidence, not legal advice."
            ),
            "fleurs_card_uri": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
            "flores_101_primary_paper_uri": (
                "https://transacl.org/index.php/tacl/article/view/3377"
            ),
        },
        "publisher_split_design": {
            "sentence_counts_train_dev_test": [1509, 150, 350],
            "speaker_disjointness_claimed": True,
            "speaker_disjointness_independently_verifiable_from_tsv": False,
        },
        "audit_type": "pinned_train_dev_metadata_only_quality_and_split_integrity",
        "audio_payload_read": False,
        "test_split_read_or_downloaded": False,
        "rows_have_speaker_identity": False,
        "sentence_id_used_as_source_group": True,
        "sample_rate_hz_from_official_schema": SAMPLE_RATE,
        "train": train,
        "dev": dev,
        "cross_split_overlap": {
            "sentence_ids": len(train_sentence_ids & dev_sentence_ids),
            "audio_filenames": len(train_filenames & dev_filenames),
            "normalized_transcriptions": len(train_texts & dev_texts),
        },
        "interpretation": (
            "Sentence IDs recur across multiple recordings and are the conservative split "
            "group. Speaker-disjointness is reported by the publisher but cannot be verified "
            "from these TSV columns. This is read-speech transcription evidence only."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tsv", type=Path, required=True)
    parser.add_argument("--dev-tsv", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    if receipt.get("dataset") != DATASET or receipt.get("revision") != REVISION:
        raise ValueError("source receipt does not match the pinned FLEURS revision")
    paths = {"train": args.train_tsv, "dev": args.dev_tsv}
    for split, path in paths.items():
        actual_hash = sha256_file(path)
        receipt_hash = receipt.get("downloaded_files", {}).get(f"{split}.tsv", {}).get(
            "sha256"
        )
        if actual_hash != EXPECTED_SHA256[split] or receipt_hash != actual_hash:
            raise ValueError(f"{split} TSV hash differs from the pinned source receipt")

    result = audit_metadata(read_tsv(args.train_tsv), read_tsv(args.dev_tsv))
    result["source_hashes"] = {
        f"{split}_tsv_sha256": sha256_file(path) for split, path in paths.items()
    }
    result["receipt_sha256"] = sha256_file(args.receipt)
    result["auditor_sha256"] = sha256_file(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "train_audio_rows": result["train"]["audio_rows"],
                "train_sentence_groups": result["train"]["unique_sentence_groups"],
                "dev_audio_rows": result["dev"]["audio_rows"],
                "dev_sentence_groups": result["dev"]["unique_sentence_groups"],
                "cross_split_overlap": result["cross_split_overlap"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
