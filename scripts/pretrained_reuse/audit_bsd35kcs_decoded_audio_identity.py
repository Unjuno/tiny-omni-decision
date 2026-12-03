"""Detect exact decoded-WAV duplicates without altering the manifest or media."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

IDENTITY_DOMAIN = b"tiny-omni-decision:bsd35kcs:decoded-pcm-identity:v1\0"


def decoded_audio_identity(wav_bytes: bytes) -> str:
    """Hash original PCM samples with rate/channel/format metadata included.

    No downmixing, resampling, normalization, or floating-point conversion is
    performed. RIFF container metadata is excluded from identity.
    """
    with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
        return decoded_audio_identity_from_wave(audio)


def decoded_audio_identity_from_wave(audio: wave.Wave_read) -> str:
    """Hash a PCM WAV stream without retaining its decoded payload in memory."""
    channels = audio.getnchannels()
    sample_width = audio.getsampwidth()
    sample_rate = audio.getframerate()
    frame_count = audio.getnframes()
    if min(channels, sample_width, sample_rate, frame_count) <= 0:
        raise ValueError("WAV has invalid audio dimensions")
    if audio.getcomptype() != "NONE":
        raise ValueError("decoded identity currently requires uncompressed PCM WAV")
    digest = hashlib.sha256()
    digest.update(IDENTITY_DOMAIN)
    digest.update(struct.pack(">IIII", channels, sample_width, sample_rate, frame_count))
    sample_bytes = 0
    while payload := audio.readframes(65_536):
        sample_bytes += len(payload)
        digest.update(payload)
    if sample_bytes != frame_count * channels * sample_width:
        raise ValueError("WAV decoded sample payload is truncated")
    return digest.hexdigest()


def _cross_group_summary(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    duplicate_groups = [members for members in groups.values() if len(members) > 1]
    return {
        "unique_identities": len(groups),
        "duplicate_groups": len(duplicate_groups),
        "duplicate_excess_rows": sum(len(members) - 1 for members in duplicate_groups),
        "cross_class_groups": sum(
            len({str(row.get("class", "")) for row in members}) > 1
            for members in duplicate_groups
        ),
        "cross_uploader_groups": sum(
            len({str(row.get("uploader", "")).casefold() for row in members}) > 1
            for members in duplicate_groups
        ),
    }


def audit_decoded_identity(
    run_dir: Path,
    *,
    expected_prefix_rows: int,
    expected_prefix_sha256: str,
) -> dict[str, Any]:
    """Hash a previously pinned JSONL prefix and its exact decoded audio."""
    root = run_dir.resolve(strict=True)
    manifest_path = root / "media-manifest.jsonl"
    raw = manifest_path.read_bytes()
    lines = raw.splitlines(keepends=True)
    if expected_prefix_rows <= 0 or len(lines) < expected_prefix_rows:
        raise ValueError("manifest has fewer rows than the requested pinned prefix")
    prefix_lines = lines[:expected_prefix_rows]
    if not prefix_lines[-1].endswith(b"\n"):
        raise ValueError("pinned manifest prefix ends with an incomplete JSONL row")
    prefix_bytes = b"".join(prefix_lines)
    prefix_hash = hashlib.sha256(prefix_bytes).hexdigest()
    if prefix_hash != expected_prefix_sha256:
        raise ValueError("pinned manifest prefix SHA-256 mismatch")

    rows: list[dict[str, Any]] = []
    for line in prefix_lines:
        row = json.loads(line)
        relative = Path(str(row.get("relative_path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe media path in pinned manifest prefix")
        media = (root / relative).resolve(strict=True)
        if not media.is_relative_to(root) or not media.is_file():
            raise ValueError("media path escapes the acquisition directory")
        payload = media.read_bytes()
        encoded_hash = hashlib.sha256(payload).hexdigest()
        if encoded_hash != row.get("file_sha256"):
            raise ValueError("encoded media SHA-256 mismatch")
        row["_encoded_identity"] = encoded_hash
        row["_decoded_identity"] = decoded_audio_identity(payload)
        rows.append(row)

    encoded = _cross_group_summary(rows, "_encoded_identity")
    decoded = _cross_group_summary(rows, "_decoded_identity")
    decoded_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        decoded_groups[str(row["_decoded_identity"])].append(row)
    container_variation_groups = sum(
        len(members) > 1 and len({str(row["_encoded_identity"]) for row in members}) > 1
        for members in decoded_groups.values()
    )
    return {
        "schema_version": 1,
        "status": "PASS_DECODED_IDENTITY_AUDIT",
        "prefix_rows": len(rows),
        "prefix_manifest_sha256": prefix_hash,
        "encoded_file_identity": encoded,
        "decoded_audio_identity": decoded,
        "decoded_duplicate_groups_with_container_variation": container_variation_groups,
        "all_encoded_file_hashes_verified": True,
        "all_wav_payloads_decoded_exactly": True,
        "transforms_applied": [],
        "source_labels_human_verified": False,
        "fit_admission": False,
        "sealed_evaluation_accessed": False,
    }


def write_report_new(path: Path, result: dict[str, Any]) -> None:
    """Create a report without replacing a previous audit artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--expected-prefix-rows", required=True, type=int)
    parser.add_argument("--expected-prefix-sha256", required=True)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()
    result = audit_decoded_identity(
        args.run_dir,
        expected_prefix_rows=args.expected_prefix_rows,
        expected_prefix_sha256=args.expected_prefix_sha256,
    )
    write_report_new(args.output_json, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
