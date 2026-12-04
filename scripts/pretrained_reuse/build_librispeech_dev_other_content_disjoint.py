"""Rebuild dev-other choices after excluding text exposed in the old dev-clean cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tiny_omni_decision.librispeech import (  # noqa: E402
    build_librispeech_development_decisions,
    normalize_transcript,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_reference(dev_clean_root: Path) -> dict[str, set[str]]:
    """Read the already exposed dev-clean transcripts and verify their media hashes."""
    if dev_clean_root.name != "dev-clean":
        raise ValueError("reference root must be the official dev-clean directory")
    ids: set[str] = set()
    speakers: set[str] = set()
    texts: set[str] = set()
    assets: set[str] = set()
    transcripts = sorted(dev_clean_root.rglob("*.trans.txt"), key=lambda path: path.as_posix())
    if not transcripts:
        raise FileNotFoundError(f"no dev-clean transcripts under {dev_clean_root}")
    for transcript_path in transcripts:
        for line_number, line in enumerate(
            transcript_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            utterance_id, separator, transcript = line.partition(" ")
            if not separator or not transcript.strip():
                raise ValueError(f"malformed dev-clean transcript: {transcript_path}:{line_number}")
            speaker_id = utterance_id.split("-", maxsplit=1)[0]
            chapter_id = utterance_id.split("-")[1] if len(utterance_id.split("-")) == 3 else ""
            if (
                not utterance_id.startswith(f"{speaker_id}-")
                or transcript_path.parent.name != chapter_id
                or transcript_path.parent.parent.name != speaker_id
                or utterance_id in ids
            ):
                raise ValueError(f"invalid or duplicate dev-clean ID: {utterance_id}")
            media_path = transcript_path.parent / f"{utterance_id}.flac"
            if not media_path.is_file() or media_path.is_symlink():
                raise FileNotFoundError(media_path)
            ids.add(utterance_id)
            speakers.add(speaker_id)
            texts.add(normalize_transcript(transcript))
            assets.add(_sha256(media_path))
    return {"ids": ids, "speakers": speakers, "texts": texts, "assets": assets}


def content_disjoint_records(
    rows: list[dict[str, Any]], reference: dict[str, set[str]], artifact_root: Path
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Validate media and remove every dev-other target matching old dev-clean text."""
    kept: list[dict[str, str]] = []
    ids: set[str] = set()
    excluded_ids: list[str] = []
    excluded_text_hashes: set[str] = set()
    for row in rows:
        if row.get("split") != "validation" or row.get("modality") != "audio":
            raise ValueError("input corpus must contain audio validation examples only")
        utterance_id = str(row["source_record_id"])
        parts = utterance_id.split("-")
        if len(parts) != 3 or utterance_id in ids:
            raise ValueError(f"invalid or duplicate dev-other ID: {utterance_id}")
        ids.add(utterance_id)
        speaker_id, chapter_id, _ = parts
        media = row["media"][0]
        media_path = (artifact_root / str(media["path"])).resolve(strict=True)
        if artifact_root.resolve() not in media_path.parents or media_path.is_symlink():
            raise ValueError(f"media path escapes candidate root: {media_path}")
        if _sha256(media_path) != str(media["sha256"]):
            raise ValueError(f"media SHA-256 mismatch: {media_path}")
        transcript = str(row.get("source_target") or row["target"])
        normalized = normalize_transcript(transcript)
        if not normalized:
            raise ValueError(f"empty normalized transcript: {utterance_id}")
        if normalized in reference["texts"]:
            excluded_ids.append(utterance_id)
            excluded_text_hashes.add(hashlib.sha256(normalized.encode("utf-8")).hexdigest())
            continue
        kept.append(
            {
                "split": "validation",
                "speaker_id": speaker_id,
                "chapter_id": chapter_id,
                "utterance_id": utterance_id,
                "transcript": transcript,
                "media_path": str(media["path"]),
                "media_sha256": str(media["sha256"]),
            }
        )

    kept_ids = {row["utterance_id"] for row in kept}
    kept_speakers = {row["speaker_id"] for row in kept}
    kept_texts = {normalize_transcript(row["transcript"]) for row in kept}
    kept_assets = {row["media_sha256"] for row in kept}
    overlaps = {
        "utterance_ids": len(kept_ids & reference["ids"]),
        "speaker_ids": len(kept_speakers & reference["speakers"]),
        "normalized_content": len(kept_texts & reference["texts"]),
        "media_sha256": len(kept_assets & reference["assets"]),
    }
    if any(overlaps.values()):
        raise ValueError(f"dev-other still overlaps dev-clean: {overlaps}")
    return kept, {
        "input_rows": len(rows),
        "excluded_rows_for_dev_clean_content_overlap": len(excluded_ids),
        "excluded_utterance_ids": sorted(excluded_ids),
        "excluded_normalized_content_sha256": sorted(excluded_text_hashes),
        "retained_rows": len(kept),
        "overlap_with_dev_clean": overlaps,
    }


def rebuild(
    *,
    input_corpus: Path,
    artifact_root: Path,
    dev_clean_root: Path,
    output_corpus: Path,
    output_metadata: Path,
    revision: str,
    seed: int,
) -> dict[str, Any]:
    if output_corpus.exists() or output_metadata.exists():
        raise FileExistsError("refusing to overwrite a previous content-disjoint build")
    rows = [
        json.loads(line)
        for line in input_corpus.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reference = read_reference(dev_clean_root)
    records, filter_audit = content_disjoint_records(rows, reference, artifact_root)
    examples, accounting = build_librispeech_development_decisions(
        records, revision=revision, seed=seed
    )
    output_corpus.parent.mkdir(parents=True, exist_ok=True)
    with output_corpus.open("x", encoding="utf-8", newline="\n") as stream:
        for example in examples:
            stream.write(example.model_dump_json(exclude_none=True) + "\n")
    report = {
        "dataset": "OpenSLR SLR12 LibriSpeech dev-other",
        "usage": "development evaluation only",
        "input_corpus_sha256": _sha256(input_corpus),
        "output_corpus_sha256": _sha256(output_corpus),
        "dev_clean_reference_transcript_count": len(reference["ids"]),
        "dev_clean_reference_unique_text_count": len(reference["texts"]),
        "dev_clean_reference_unique_audio_count": len(reference["assets"]),
        "seed": seed,
        "source_revision": revision,
        "filter_audit": filter_audit,
        "accounting": accounting,
        "sealed_audit_loaded": False,
        "test_archives_loaded": False,
        "training_performed": False,
    }
    output_metadata.parent.mkdir(parents=True, exist_ok=True)
    output_metadata.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-corpus", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--dev-clean-root", type=Path, required=True)
    parser.add_argument("--output-corpus", type=Path, required=True)
    parser.add_argument("--output-metadata", type=Path, required=True)
    parser.add_argument("--revision", default="96519bc4ce8e8a57f84fd03b8833553f51e76dfc")
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()
    print(
        json.dumps(
            rebuild(
                input_corpus=args.input_corpus,
                artifact_root=args.artifact_root,
                dev_clean_root=args.dev_clean_root,
                output_corpus=args.output_corpus,
                output_metadata=args.output_metadata,
                revision=args.revision,
                seed=args.seed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
