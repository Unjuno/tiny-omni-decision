"""Audit CMUdict coverage using only speakers in a frozen training JSONL."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[A-Z]+(?:'[A-Z]+)?")
_ALT_PRON_RE = re.compile(r"\(\d+\)$")
_GRAPHEME_INVENTORY = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ' ")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_speakers(train_jsonl: Path) -> set[str]:
    speakers: set[str] = set()
    sample_ids: set[str] = set()
    for line_number, line in enumerate(train_jsonl.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        row = json.loads(line)
        speaker = str(row["speaker_id"])
        sample_id = str(row["sample_id"])
        if sample_id in sample_ids:
            raise ValueError(f"duplicate training sample ID at line {line_number}: {sample_id}")
        sample_ids.add(sample_id)
        if sample_id.split("-", maxsplit=1)[0] != speaker:
            raise ValueError(f"sample/speaker mismatch at line {line_number}: {sample_id}")
        speakers.add(speaker)
    if not speakers:
        raise ValueError("training JSONL contains no speaker IDs")
    return speakers


def _read_pronunciations(cmudict: Path) -> set[str]:
    words: set[str] = set()
    for line in cmudict.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(";;;"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            words.add(_ALT_PRON_RE.sub("", parts[0]).upper())
    if not words:
        raise ValueError("CMUdict contains no pronunciations")
    return words


def audit_train_only_oov(
    *, train_jsonl: Path, corpus_root: Path, cmudict: Path
) -> dict[str, Any]:
    """Count lexicon coverage under train speakers; never opens other speakers."""
    root = corpus_root.resolve(strict=True)
    speakers = _read_speakers(train_jsonl)
    pronunciations = _read_pronunciations(cmudict)
    files: list[Path] = []
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    oov_words: collections.Counter[str] = collections.Counter()
    total_rows = oov_rows = covered_rows = total_tokens = empty_rows = 0
    duplicate_text_rows = unsupported_grapheme_rows = 0

    for speaker in sorted(speakers):
        speaker_dir = (root / speaker).resolve(strict=True)
        if root not in speaker_dir.parents:
            raise ValueError(f"speaker path escapes corpus root: {speaker}")
        if not speaker_dir.is_dir():
            raise FileNotFoundError(speaker_dir)
        for transcript in sorted(speaker_dir.rglob("*.trans.txt"), key=lambda p: p.as_posix()):
            files.append(transcript)
            for line_number, line in enumerate(
                transcript.read_text(encoding="utf-8").splitlines(),
                1,
            ):
                sample_id, separator, raw_text = line.partition(" ")
                if not separator or not raw_text.strip():
                    raise ValueError(f"malformed train transcript: {transcript}:{line_number}")
                if sample_id.split("-", maxsplit=1)[0] != speaker:
                    raise ValueError(f"transcript speaker mismatch: {transcript}:{line_number}")
                if sample_id in seen_ids:
                    raise ValueError(f"duplicate train utterance ID: {sample_id}")
                seen_ids.add(sample_id)
                words = _WORD_RE.findall(raw_text.upper())
                total_rows += 1
                total_tokens += len(words)
                if not words:
                    empty_rows += 1
                normalized = " ".join(words)
                duplicate_text_rows += normalized in seen_text
                seen_text.add(normalized)
                missing = [word for word in words if word not in pronunciations]
                if missing:
                    oov_rows += 1
                    oov_words.update(missing)
                else:
                    covered_rows += 1
                if any(char not in _GRAPHEME_INVENTORY for char in normalized):
                    unsupported_grapheme_rows += 1

    if not total_rows or not total_tokens:
        raise ValueError("no normalized training transcripts found for requested speakers")
    return {
        "schema_version": 1,
        "scope": "train speaker IDs only; validation and sealed audit transcripts are not opened",
        "corpus_split": "LibriSpeech train-clean-100",
        "train_jsonl_sha256": _sha256(train_jsonl),
        "cmudict_sha256": _sha256(cmudict),
        "train_speaker_count": len(speakers),
        "transcript_file_count": len(files),
        "raw_unique_utterance_count": len(seen_ids),
        "cmudict_covered_utterance_count": covered_rows,
        "utterances_with_oov_count": oov_rows,
        "utterance_oov_rate": oov_rows / total_rows,
        "oov_word_occurrence_count": sum(oov_words.values()),
        "unique_oov_word_type_count": len(oov_words),
        "oov_word_occurrence_rate": sum(oov_words.values()) / total_tokens,
        "top_40_oov_words": [list(item) for item in oov_words.most_common(40)],
        "empty_normalized_transcript_count": empty_rows,
        "duplicate_normalized_text_rows": duplicate_text_rows,
        "unsupported_basic_english_grapheme_row_count": unsupported_grapheme_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--cmudict", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {args.output}")
    report = audit_train_only_oov(
        train_jsonl=args.train_jsonl,
        corpus_root=args.corpus_root,
        cmudict=args.cmudict,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()


