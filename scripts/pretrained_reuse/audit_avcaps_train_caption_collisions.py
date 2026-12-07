"""Audit cross-clip caption collisions in the pinned AVCaps TRAIN annotations.

Only caption strings and TRAIN video IDs are read. No media or published
validation/test split is accessed. The emitted report contains no raw captions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

SOURCE_URL = "https://zenodo.org/api/records/14536325/files/train_captions.json/content"
SOURCE_REVISION = "zenodo:14536325:v1:2024-12-20"
SOURCE_SHA256 = "583ceb03a913d53e9483fcd1912783b5fa004fbeff35ec093a5190b2c2ac16ba"
CAPTION_FIELDS = (
    "audio_captions",
    "visual_captions",
    "audio_visual_captions",
    "GPT_AV_captions",
)
_WORD = re.compile(r"\w+", re.UNICODE)


def normalize_caption(caption: str) -> str:
    """Normalize superficial Unicode/case/punctuation differences."""
    normalized = unicodedata.normalize("NFKC", caption).casefold()
    return " ".join(_WORD.findall(normalized))


def build_multi_positive_index(
    records: dict[str, dict[str, Any]], field: str
) -> dict[str, frozenset[str]]:
    """Map each normalized caption to every TRAIN clip it annotates positively."""
    if field not in CAPTION_FIELDS:
        raise ValueError(f"unsupported caption field: {field}")
    positives: dict[str, set[str]] = defaultdict(set)
    for video_id, record in records.items():
        captions = record.get(field)
        if not isinstance(video_id, str) or not video_id:
            raise ValueError("video IDs must be non-empty strings")
        if not isinstance(captions, list) or any(
            not isinstance(caption, str) for caption in captions
        ):
            raise ValueError(f"{field} must be a list of strings for every video")
        for caption in {normalize_caption(value) for value in captions}:
            if caption:
                positives[caption].add(video_id)
    return {caption: frozenset(video_ids) for caption, video_ids in positives.items()}


def candidate_status(video_id: str, known_positive_video_ids: frozenset[str]) -> str:
    """Return positive or unknown; captions never imply an unobserved negative."""
    return "positive" if video_id in known_positive_video_ids else "unknown"


def collision_summary(records: dict[str, dict[str, Any]], field: str) -> dict[str, int]:
    index = build_multi_positive_index(records, field)
    colliding = [video_ids for video_ids in index.values() if len(video_ids) > 1]
    affected_video_ids = set().union(*colliding) if colliding else set()
    return {
        "unique_normalized_captions": len(index),
        "caption_keys_shared_across_clips": len(colliding),
        "caption_video_associations_for_shared_keys": sum(map(len, colliding)),
        "distinct_affected_video_records": len(affected_video_ids),
        "max_positive_video_count_for_one_caption": max(map(len, colliding), default=1),
    }


def audit_payload(payload: bytes) -> dict[str, Any]:
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_sha256 != SOURCE_SHA256:
        raise ValueError(
            f"TRAIN caption SHA-256 mismatch: expected {SOURCE_SHA256}, got {actual_sha256}"
        )
    records = json.loads(payload)
    if not isinstance(records, dict) or not records:
        raise ValueError("expected a non-empty video-ID keyed TRAIN JSON object")
    summaries = {field: collision_summary(records, field) for field in CAPTION_FIELDS}
    return {
        "schema_version": 1,
        "source_revision": SOURCE_REVISION,
        "source_url": SOURCE_URL,
        "source_sha256": actual_sha256,
        "source_bytes": len(payload),
        "split_accessed": "TRAIN only",
        "train_video_records": len(records),
        "normalization": "Unicode NFKC, casefold, Unicode word-token sequence",
        "caption_fields": summaries,
        "label_contract": {
            "caption_matches_annotated_video": "positive",
            "caption_matches_other_video_without_annotation": "unknown",
            "unknown_must_not_be_converted_to_negative": True,
            "all_video_ids_with_positive_caption_annotation_must_be_retained": True,
        },
        "raw_caption_text_emitted": False,
        "media_accessed": False,
        "validation_or_test_accessed": False,
        "sealed_audit_accessed": False,
        "model_or_gpu_used": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="pinned TRAIN JSON")
    parser.add_argument("--output", type=Path, required=True, help="output JSON path")
    args = parser.parse_args()
    result = audit_payload(args.input.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["caption_fields"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
