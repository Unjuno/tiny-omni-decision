"""Measure technical audio-content quality without dropping examples."""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import statistics
import sys
import wave
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _quantile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("cannot compute quantile of empty values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_audio_content(run_dir: Path) -> dict[str, Any]:
    """Summarize declared-format WAV integrity and signal levels for a manifest snapshot.

    This is descriptive only: no thresholds remove rows, and an in-progress
    acquisition is allowed so that prefix diagnostics can be reproduced.
    """
    run_dir = run_dir.resolve(strict=True)
    manifest_path = run_dir / "media-manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError("media-manifest.jsonl is required")
    manifest_bytes = manifest_path.read_bytes()
    rows = [json.loads(line) for line in manifest_bytes.splitlines() if line.strip()]
    if not rows:
        raise ValueError("media manifest is empty")

    durations: list[float] = []
    rms_levels: list[float] = []
    zero_fractions: list[float] = []
    near_full_scale_fractions: list[float] = []
    classes: Counter[str] = Counter()
    uploaders: Counter[str] = Counter()
    declared_hashes: Counter[str] = Counter()
    per_file: list[dict[str, Any]] = []

    for row in rows:
        sound_id = str(row["sound_id"])
        relative_path = Path(str(row["relative_path"]))
        path = (run_dir / relative_path).resolve(strict=True)
        if not path.is_relative_to(run_dir) or not path.is_file():
            raise ValueError(f"media path escapes run directory for {sound_id}")
        if path.stat().st_size != int(row["file_bytes"]):
            raise ValueError(f"file size differs from manifest for {sound_id}")
        actual_sha256 = _sha256_file(path)
        if actual_sha256 != row.get("file_sha256"):
            raise ValueError(f"file SHA-256 differs from manifest for {sound_id}")

        with wave.open(str(path), "rb") as source:
            if (source.getnchannels(), source.getframerate(), source.getsampwidth()) != (
                1,
                44_100,
                2,
            ):
                raise ValueError(f"unexpected WAV format for {sound_id}")
            frame_count = source.getnframes()
            sample_count = zero_count = near_full_scale_count = square_sum = 0
            while True:
                payload = source.readframes(65_536)
                if not payload:
                    break
                samples = array.array("h")
                samples.frombytes(payload)
                if sys.byteorder != "little":
                    samples.byteswap()
                sample_count += len(samples)
                zero_count += sum(sample == 0 for sample in samples)
                near_full_scale_count += sum(abs(sample) >= 32_760 for sample in samples)
                square_sum += sum(sample * sample for sample in samples)
            if sample_count != frame_count or sample_count == 0:
                raise ValueError(f"decoded sample count mismatch for {sound_id}")

        duration = frame_count / 44_100
        declared_shape = row.get("audio_shape")
        if not isinstance(declared_shape, dict) or (
            declared_shape.get("channels") != 1
            or declared_shape.get("sample_rate") != 44_100
            or declared_shape.get("sample_width_bytes") != 2
            or not math.isclose(
                float(declared_shape.get("duration_seconds", -1)),
                duration,
                rel_tol=0,
                abs_tol=1e-9,
            )
        ):
            raise ValueError(f"audio shape differs from manifest for {sound_id}")
        rms = math.sqrt(square_sum / sample_count) / 32_768
        zero_fraction = zero_count / sample_count
        near_full_scale_fraction = near_full_scale_count / sample_count
        durations.append(duration)
        rms_levels.append(rms)
        zero_fractions.append(zero_fraction)
        near_full_scale_fractions.append(near_full_scale_fraction)
        classes[str(row["class"])] += 1
        uploaders[str(row["uploader"])] += 1
        declared_hashes[str(row["file_sha256"])] += 1
        per_file.append(
            {
                "sound_id": sound_id,
                "class": str(row["class"]),
                "duration_seconds": duration,
                "normalized_rms": rms,
                "zero_sample_fraction": zero_fraction,
                "near_full_scale_fraction": near_full_scale_fraction,
            }
        )

    def summarize(values: list[float]) -> dict[str, float]:
        return {
            "p05": _quantile(values, 0.05),
            "median": statistics.median(values),
            "p95": _quantile(values, 0.95),
            "max": max(values),
        }

    return {
        "schema_version": 1,
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "run_dir": str(run_dir),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_rows": len(rows),
        "analyzed_rows": len(per_file),
        "verified_file_sha256_count": len(per_file),
        "class_count": len(classes),
        "uploader_count": len(uploaders),
        "exact_duplicate_declared_hash_excess": sum(
            count - 1 for count in declared_hashes.values() if count > 1
        ),
        "duration_seconds": summarize(durations),
        "normalized_rms": summarize(rms_levels),
        "zero_sample_fraction": summarize(zero_fractions),
        "near_full_scale_fraction": summarize(near_full_scale_fractions),
        "files_with_near_full_scale_fraction_over_10pct": sum(
            value > 0.10 for value in near_full_scale_fractions
        ),
        "class_counts": dict(sorted(classes.items())),
        "largest_uploader_group_size": max(uploaders.values()),
        "highest_near_full_scale_examples": sorted(
            per_file, key=lambda item: item["near_full_scale_fraction"], reverse=True
        )[:10],
        "lowest_rms_examples": sorted(per_file, key=lambda item: item["normalized_rms"])[
            :10
        ],
        "policy": "descriptive only; no example is excluded or relabeled",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_audio_content(args.run_dir)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
