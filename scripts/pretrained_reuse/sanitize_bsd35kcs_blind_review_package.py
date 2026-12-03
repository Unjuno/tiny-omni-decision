"""Create a metadata-stripped copy of an unanswered BSD35k-CS blind review."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from scripts.pretrained_reuse.build_bsd35kcs_blind_review_package import (
    _copy_wav_without_metadata,
    _sha256_bytes,
)

ALLOWED_NON_AUDIO_FILES = {
    "instructions.txt",
    "package-manifest.json",
    "reviewer-1.csv",
    "reviewer-2.csv",
    "taxonomy.txt",
}


def _verify_unanswered(package_dir: Path) -> None:
    for number in (1, 2):
        path = package_dir / f"reviewer-{number}.csv"
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ValueError(f"{path.name} has no header")
            for row in reader:
                if any(
                    str(row.get(field, "") or "").strip()
                    for field in (
                        "judgment",
                        "confidence_1_to_5",
                        "ambiguous_reason",
                        "notes",
                    )
                ):
                    raise ValueError("cannot repackage a review with submitted responses")


def sanitize_review_package(
    *,
    package_dir: Path,
    restricted_key_path: Path,
    output_package_dir: Path,
    output_restricted_key_path: Path,
) -> dict[str, Any]:
    """Write a fresh package/key pair; the inputs are never modified."""
    if output_package_dir.exists() or output_restricted_key_path.exists():
        raise FileExistsError("sanitized package and key destinations must be new")
    if output_package_dir.resolve() == output_restricted_key_path.resolve():
        raise ValueError("review package and restricted key must be separate")
    _verify_unanswered(package_dir)
    manifest_path = package_dir / "package-manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("status") != "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED":
        raise ValueError("input is not an unanswered blinded review package")
    if manifest.get("audio_metadata_policy"):
        raise ValueError("input package already declares a metadata-removal policy")
    if manifest.get("source_labels_or_ids_included") is not False:
        raise ValueError("input package is not source-label blinded")

    key_bytes = restricted_key_path.read_bytes()
    key = json.loads(key_bytes)
    if key.get("status") != "RESTRICTED_KEY_KEEP_SEPARATE_FROM_REVIEWERS":
        raise ValueError("restricted key has an unexpected status")
    rows = key.get("rows")
    if not isinstance(rows, list):
        raise ValueError("restricted key rows are missing")
    by_blind_id = {
        str(row.get("blind_id", "")): row
        for row in rows
        if row.get("review_status", "reviewable") == "reviewable"
    }
    if not by_blind_id or "" in by_blind_id:
        raise ValueError("restricted key has no valid reviewable rows")

    actual_files = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    audio_paths = {
        name for name in actual_files if name.startswith("audio/") and name.endswith(".wav")
    }
    non_audio = actual_files - audio_paths
    required_files = ALLOWED_NON_AUDIO_FILES - {"taxonomy.txt"}
    if non_audio not in (required_files, ALLOWED_NON_AUDIO_FILES):
        raise ValueError("review package contains an unexpected file set")
    expected_audio = {f"audio/{blind_id}.wav" for blind_id in by_blind_id}
    if audio_paths != expected_audio:
        raise ValueError("package audio file set differs from the restricted key")

    output_package_dir.parent.mkdir(parents=True, exist_ok=True)
    output_restricted_key_path.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(
        tempfile.mkdtemp(
            prefix="bsd35kcs-sanitized-review-", dir=output_package_dir.parent
        )
    )
    temp_package = temp_root / "package"
    temp_key = temp_root / "restricted-key.json"
    try:
        temp_package.mkdir()
        for relative in sorted(non_audio):
            (temp_package / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(package_dir / relative, temp_package / relative)
        audio_dir = temp_package / "audio"
        audio_dir.mkdir()
        hashes: list[str] = []
        for relative in sorted(audio_paths):
            blind_id = Path(relative).stem
            destination = audio_dir / f"{blind_id}.wav"
            digest = _copy_wav_without_metadata(package_dir / relative, destination)
            hashes.append(digest)
            row = by_blind_id[blind_id]
            row.setdefault("source_file_sha256", row.get("file_sha256", ""))
            row["file_sha256"] = digest

        manifest["schema_version"] = 2
        manifest["study_id"] = f"{manifest['study_id']}-metadata-stripped-v2"
        manifest["source_package_manifest_sha256"] = _sha256_bytes(manifest_bytes)
        manifest["audio_metadata_policy"] = (
            "RIFF fmt and data chunks only; all other chunks removed"
        )
        manifest["audio_sha256_set"] = _sha256_bytes("\n".join(sorted(hashes)).encode("utf-8"))
        (temp_package / "package-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        key["schema_version"] = 2
        key["study_id"] = manifest["study_id"]
        temp_key.write_text(json.dumps(key, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temp_package, output_package_dir)
        os.replace(temp_key, output_restricted_key_path)
        return {
            "status": "PASS",
            "audio_count": len(hashes),
            "package_manifest_sha256": _sha256_bytes(
                (output_package_dir / "package-manifest.json").read_bytes()
            ),
            "restricted_key_sha256": _sha256_bytes(output_restricted_key_path.read_bytes()),
            "audio_sha256_set": manifest["audio_sha256_set"],
        }
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("restricted_key", type=Path)
    parser.add_argument("--output-package", required=True, type=Path)
    parser.add_argument("--output-key", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            sanitize_review_package(
                package_dir=args.package_dir,
                restricted_key_path=args.restricted_key,
                output_package_dir=args.output_package,
                output_restricted_key_path=args.output_key,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
