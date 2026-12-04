"""Deterministic speaker-disjoint LibriSpeech splits and integrity gates."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping


def assign_speaker_splits(
    speaker_ids: Iterable[str], *, seed: int = 17
) -> dict[str, str]:
    """Assign entire speakers deterministically to 70/15/15 train/val/audit groups."""
    speakers = sorted(set(speaker_ids))
    if len(speakers) < 10:
        raise ValueError("at least ten independent speakers are required")
    ordered = sorted(speakers, key=lambda item: hashlib.sha256(f"{seed}:{item}".encode()).digest())
    train_end = int(len(ordered) * 0.70)
    validation_end = int(len(ordered) * 0.85)
    if train_end < 1 or validation_end <= train_end or validation_end >= len(ordered):
        raise ValueError("speaker count cannot support nonempty train/validation/audit splits")
    return {
        speaker: (
            "train"
            if index < train_end
            else "validation"
            if index < validation_end
            else "sealed_audit"
        )
        for index, speaker in enumerate(ordered)
    }


def keep_one_normalized_target_per_text(
    rows: Iterable[Mapping[str, str]], *, seed: int = 17
) -> tuple[list[dict[str, str]], int]:
    """Keep a stable single occurrence of each normalized transcript across splits."""
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for raw in rows:
        row = dict(raw)
        text = " ".join(row["normalized_text"].upper().split())
        if not text or not row.get("sample_id") or not row.get("split"):
            raise ValueError("rows require sample_id, split, and normalized_text")
        row["normalized_text"] = text
        groups[text].append(row)
    kept = []
    split_priority = {"train": 0, "validation": 1, "sealed_audit": 2}
    for text, candidates in groups.items():
        winner = min(
            candidates,
            key=lambda row: (
                split_priority.get(row["split"], 3),
                hashlib.sha256(f"{seed}:{text}:{row['sample_id']}".encode()).digest(),
            ),
        )
        kept.append(winner)
    kept.sort(key=lambda row: row["sample_id"])
    return kept, sum(len(group) - 1 for group in groups.values())


def assert_disjoint_splits(rows: Iterable[Mapping[str, str]]) -> None:
    """Reject speaker, normalized-target, or media identity overlap across splits."""
    seen: dict[str, dict[str, str]] = {
        "speaker_id": {},
        "normalized_text": {},
        "media_sha256": {},
    }
    for row in rows:
        split = str(row["split"])
        for field, owners in seen.items():
            value = str(row[field])
            prior = owners.setdefault(value, split)
            if prior != split:
                raise ValueError(f"{field} overlap across {prior}/{split} splits")


def keep_unique_media_assets(
    rows: Iterable[Mapping[str, str]], *, seed: int = 17
) -> tuple[list[dict[str, str]], int]:
    """Deduplicate identical audio assets and reject conflicting transcript labels."""
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for raw in rows:
        row = dict(raw)
        groups[row["media_sha256"]].append(row)
    kept = []
    split_priority = {"train": 0, "validation": 1, "sealed_audit": 2}
    for media_hash, candidates in groups.items():
        texts = {row["normalized_text"] for row in candidates}
        if len(texts) > 1:
            raise ValueError(f"identical media {media_hash} has conflicting normalized transcripts")
        winner = min(
            candidates,
            key=lambda row: (
                split_priority.get(row["split"], 3),
                hashlib.sha256(f"{seed}:{media_hash}:{row['sample_id']}".encode()).digest(),
            ),
        )
        kept.append(winner)
    kept.sort(key=lambda row: row["sample_id"])
    return kept, sum(len(group) - 1 for group in groups.values())
