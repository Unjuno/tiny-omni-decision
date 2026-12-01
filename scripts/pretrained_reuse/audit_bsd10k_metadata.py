"""Audit BSD10k v1.2 metadata without opening audio or model features."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

RECORD_ID = "19868804"
DOI = "10.5281/zenodo.19868804"
VERSION = "1.2"
METADATA_MEMBER = "metadata/BSD10k_metadata.csv"
EXPECTED_ARCHIVE_SHA256 = "c090b97e5cdac221f867d5a970b0a8326833e57cfe586c5886494170b25413f1"
EXPECTED_ARCHIVE_MD5 = "4c62c705fc39b83cd351098ab314274c"
EXPECTED_ROWS = 10_956
ALLOWED_AUDIO_LICENSES = {"CC0-1.0", "CC-BY-4.0"}
REQUIRED_COLUMNS = {
    "sound_id",
    "class",
    "class_top",
    "confidence",
    "uploader",
    "license",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_license(value: str) -> str:
    """Map the source URL to a conservative, explicit license identifier."""
    url = value.strip().lower().replace("http://", "https://").rstrip("/")
    known = {
        "https://creativecommons.org/licenses/by/4.0": "CC-BY-4.0",
        "https://creativecommons.org/licenses/by/3.0": "CC-BY-3.0",
        "https://creativecommons.org/publicdomain/zero/1.0": "CC0-1.0",
        "https://creativecommons.org/licenses/by-nc/4.0": "CC-BY-NC-4.0",
        "https://creativecommons.org/licenses/by-nc/3.0": "CC-BY-NC-3.0",
        "https://creativecommons.org/licenses/sampling+/1.0": "CC-SAMPLING+-1.0",
    }
    return known.get(url, "OTHER")


def _stable_group_key(seed: int, name: str) -> bytes:
    payload = f"BSD10k-v{VERSION}|seed={seed}|{name}".encode()
    return hashlib.sha256(payload).digest()


def _group_stratified_folds(
    rows: list[dict[str, str]], *, seed: int, fold_count: int = 5
) -> dict[str, int]:
    """Deterministically balance class counts while keeping uploaders intact."""
    group_labels: dict[str, Counter[str]] = defaultdict(Counter)
    total_labels: Counter[str] = Counter()
    for row in rows:
        group = row["uploader"].strip()
        label = row["class"].strip()
        group_labels[group][label] += 1
        total_labels[label] += 1

    if len(group_labels) < fold_count:
        raise ValueError("fewer uploader groups than requested folds")

    target = {label: count / fold_count for label, count in total_labels.items()}
    sizes = {group: sum(counts.values()) for group, counts in group_labels.items()}
    order = sorted(
        group_labels,
        key=lambda group: (
            -sum(count / total_labels[label] for label, count in group_labels[group].items()),
            -sizes[group],
            _stable_group_key(seed, group),
        ),
    )

    fold_labels = [Counter() for _ in range(fold_count)]
    fold_sizes = [0] * fold_count
    desired_size = len(rows) / fold_count
    assignment: dict[str, int] = {}
    for group in order:
        counts = group_labels[group]
        size = sizes[group]
        scores: list[tuple[float, bytes, int]] = []
        for fold in range(fold_count):
            delta = sum(
                (
                    (fold_labels[fold][label] + count - target[label]) ** 2
                    - (fold_labels[fold][label] - target[label]) ** 2
                )
                / (target[label] + 1)
                for label, count in counts.items()
            )
            old_size_error = fold_sizes[fold] - desired_size
            new_size_error = old_size_error + size
            delta += 0.15 * (
                new_size_error**2 - old_size_error**2
            ) / (desired_size + 1)
            scores.append(
                (delta, _stable_group_key(seed, f"{group}|fold={fold}"), fold)
            )
        selected = min(scores)[2]
        assignment[group] = selected
        fold_labels[selected].update(counts)
        fold_sizes[selected] += size
    return assignment


def _id_hash(ids: list[str]) -> str:
    payload = "\n".join(sorted(ids)).encode("utf-8")
    return _sha256(payload)


def summarize_metadata(
    rows: list[dict[str, str]], *, seed: int = 17
) -> dict[str, Any]:
    if not rows:
        raise ValueError("metadata has no rows")
    missing = sorted(REQUIRED_COLUMNS - set(rows[0]))
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    seen_ids: set[str] = set()
    license_counts: Counter[str] = Counter()
    eligible: list[dict[str, str]] = []
    eligible_confidence_counts: Counter[str] = Counter()
    for row in rows:
        sound_id = row["sound_id"].strip()
        if not sound_id or sound_id in seen_ids:
            raise ValueError("missing or duplicate sound_id")
        seen_ids.add(sound_id)
        if not row["uploader"].strip() or not row["class"].strip():
            raise ValueError(f"missing group or label for sound_id {sound_id}")
        confidence = row["confidence"].strip()
        if confidence not in {"1", "2", "3", "4", "5"}:
            raise ValueError(f"invalid confidence value for sound_id {sound_id}")
        license_id = normalize_license(row["license"])
        license_counts[license_id] += 1
        if license_id in ALLOWED_AUDIO_LICENSES:
            eligible.append(row)
            eligible_confidence_counts[confidence] += 1

    if not eligible:
        raise ValueError("no rows have an allowed audio license")

    assignment = _group_stratified_folds(eligible, seed=seed)
    fold_rows: list[list[dict[str, str]]] = [[] for _ in range(5)]
    for row in eligible:
        fold_rows[assignment[row["uploader"].strip()]].append(row)

    train_rows = [row for idx in (0, 1, 2, 3) for row in fold_rows[idx]]
    validation_rows = fold_rows[4]
    parts = {
        "train": train_rows,
        "validation": validation_rows,
    }

    group_sets = {
        name: {row["uploader"].strip() for row in part}
        for name, part in parts.items()
    }
    asset_sets = {
        name: {row["sound_id"].strip() for row in part}
        for name, part in parts.items()
    }
    for left, right in (("train", "validation"),):
        if group_sets[left] & group_sets[right]:
            raise ValueError(f"uploader group overlap: {left}/{right}")
        if asset_sets[left] & asset_sets[right]:
            raise ValueError(f"asset overlap: {left}/{right}")

    split_summary: dict[str, Any] = {}
    for name, part in parts.items():
        item_ids = [row["sound_id"].strip() for row in part]
        summary: dict[str, Any] = {
            "examples": len(part),
            "unique_assets": len(asset_sets[name]),
            "unique_uploader_groups": len(group_sets[name]),
            "sample_id_sha256": _id_hash(item_ids),
        }
        summary["class_counts"] = dict(
            sorted(Counter(row["class"].strip() for row in part).items())
        )
        summary["class_top_counts"] = dict(
            sorted(Counter(row["class_top"].strip() for row in part).items())
        )
        summary["confidence_counts"] = dict(
            sorted(Counter(row["confidence"].strip() for row in part).items())
        )
        split_summary[name] = summary

    return {
        "source": {
            "record_id": RECORD_ID,
            "doi": DOI,
            "version": VERSION,
            "metadata_rows": len(rows),
            "unique_sound_ids": len(seen_ids),
            "unique_uploaders": len({row["uploader"].strip() for row in rows}),
        },
        "per_file_license_counts": dict(sorted(license_counts.items())),
        "audio_license_allowlist": sorted(ALLOWED_AUDIO_LICENSES),
        "eligible_audio_examples": len(eligible),
        "eligible_unique_uploaders": len(group_sets["train"] | group_sets["validation"]),
        "eligible_confidence_counts": dict(sorted(eligible_confidence_counts.items())),
        "eligible_class_counts": dict(
            sorted(Counter(row["class"].strip() for row in eligible).items())
        ),
        "split_seed": seed,
        "split_method": (
            "deterministic five-fold group-stratified greedy assignment by uploader; "
            "folds 0-3 train, fold 4 development validation"
        ),
        "split_group_overlap": 0,
        "split_asset_overlap": 0,
        "splits": split_summary,
        "validation_status": "public development data; not a blind or sealed audit",
    }


def audit_archive(path: Path, *, seed: int = 17) -> dict[str, Any]:
    archive_bytes = path.read_bytes()
    sha256 = _sha256(archive_bytes)
    md5 = hashlib.md5(archive_bytes).hexdigest()  # noqa: S324 - pinned publisher checksum
    if sha256 != EXPECTED_ARCHIVE_SHA256 or md5 != EXPECTED_ARCHIVE_MD5:
        raise ValueError("metadata.zip hash does not match pinned BSD10k v1.2 record")
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        member = archive.getinfo(METADATA_MEMBER)
        if member.file_size > 16_000_000:
            raise ValueError("metadata CSV exceeds the 16 MB audit limit")
        raw = archive.read(METADATA_MEMBER)
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} rows, got {len(rows)}")
    result = summarize_metadata(rows, seed=seed)
    result["metadata_archive"] = {
        "filename": path.name,
        "bytes": len(archive_bytes),
        "sha256": sha256,
        "md5": md5,
        "csv_member": METADATA_MEMBER,
        "csv_member_sha256": _sha256(raw),
        "csv_member_bytes": len(raw),
    }
    result["audio_media_accessed"] = False
    result["precomputed_features_accessed"] = False
    result["model_or_gpu_used"] = False
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata_zip", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=17, type=int)
    args = parser.parse_args()
    result = audit_archive(args.metadata_zip, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
