"""Screen train-only Perception Test MCQA text for explicit audio cues."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

SOURCE_MEMBER = "mc_question_train.json"
AUDIO_CUE_PATTERN = re.compile(
    r"\b(?:audio|sound|hear|heard|hearing|voice|music|noise|speech|spoken|speaking|"
    r"talking|singing|loud|quiet|silent|whisper|shout|beep|ringing|clap)\b",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analyze_train_archive(archive: Path, *, source_revision: str) -> dict[str, Any]:
    with zipfile.ZipFile(archive) as zipped:
        members = [item.filename for item in zipped.infolist()]
        if members != [SOURCE_MEMBER]:
            raise ValueError(f"Unexpected annotation archive members: {members!r}")
        videos = json.loads(zipped.read(SOURCE_MEMBER))

    if not isinstance(videos, dict) or not videos:
        raise ValueError("Expected a nonempty video-keyed training annotation object")

    cue_counts: Counter[str] = Counter()
    matching_rows: list[dict[str, Any]] = []
    question_count = 0
    for video_id, record in videos.items():
        if record.get("metadata", {}).get("split") != "train":
            raise ValueError(f"Refusing non-train annotation for {video_id}")
        for question in record.get("mc_question", []):
            question_count += 1
            text = " ".join([question.get("question", ""), *question.get("options", [])])
            matched_terms = sorted(
                {match.group(0).lower() for match in AUDIO_CUE_PATTERN.finditer(text)}
            )
            if not matched_terms:
                continue
            cue_counts.update(matched_terms)
            matching_rows.append(
                {
                    "video_id": video_id,
                    "question_id": question.get("id"),
                    "matched_terms": matched_terms,
                    "question": question.get("question", ""),
                    "options": question.get("options", []),
                    "answer_id": question.get("answer_id"),
                    "reasoning": question.get("reasoning"),
                    "tags": question.get("tag", []),
                }
            )

    return {
        "schema_version": 1,
        "source": {
            "name": "Google DeepMind Perception Test",
            "revision": source_revision,
            "split": "train only",
            "archive": archive.name,
            "archive_sha256": sha256_file(archive),
            "member": SOURCE_MEMBER,
            "video_count": len(videos),
            "question_count": question_count,
        },
        "lexical_screen": {
            "matched_question_count": len(matching_rows),
            "matched_video_count": len({row["video_id"] for row in matching_rows}),
            "cue_counts_by_question": dict(sorted(cue_counts.items())),
            "matched_rows": matching_rows,
            "semantic_audio_requirement_verified": False,
        },
        "limits": [
            "Lexical matching is only a candidate screen; it cannot prove which media are needed.",
            (
                "All matched rows require contextual review; a cue may refer to an object or "
                "visible action."
            ),
            "No media, validation, test, sealed-audit, model, feature, or prediction was accessed.",
            "No result from this lexical screen admits the dataset for fitting or model selection.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze_train_archive(args.archive, source_revision=args.source_revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
