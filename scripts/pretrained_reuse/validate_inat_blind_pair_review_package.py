"""Verify a local, label-blinded iNaturalist image/audio review package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

MEDIA_SUFFIXES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-wav": ".wav",
}
PUBLIC_ROW_KEYS = {
    "blind_id",
    "kind",
    "relative_path",
    "sha256",
    "bytes",
    "content_type",
    "width",
    "height",
    "format",
    "decoded_frames",
    "sample_rate_hz",
    "channels",
    "decoded_samples",
    "duration_seconds",
    "metadata_stripped",
}
FORBIDDEN_METADATA_KEYS = {
    "title",
    "artist",
    "album",
    "comment",
    "description",
    "genre",
    "date",
    "creation_time",
    "location",
    "author",
    "copyright",
}
FORBIDDEN_IMAGE_INFO_KEYS = {
    "exif",
    "xmp",
    "xml",
    "comment",
    "description",
    "title",
    "artist",
    "author",
    "copyright",
    "date",
    "datetime",
    "gps",
    "iptc",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_package(package_dir: Path, *, decode_media: bool = True) -> dict:
    manifest_path = package_dir / "media-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "inat_blind_review_media_manifest_v1":
        raise ValueError("unexpected media manifest format")
    if manifest.get("source_labels_or_ids_included") is not False:
        raise ValueError("public media manifest must exclude source labels and IDs")
    if manifest.get("descriptive_metadata_stripped") is not True:
        raise ValueError("descriptive source metadata must be stripped before blind review")
    rows = manifest.get("rows")
    if not isinstance(rows, list) or len(rows) != manifest.get("media_file_count"):
        raise ValueError("media manifest row count mismatch")
    pair_ids = {row.get("blind_id") for row in rows}
    if None in pair_ids:
        raise ValueError("media manifest row lacks blind ID")
    kinds_by_pair = Counter(row.get("blind_id") for row in rows)
    if any(kinds_by_pair[pair_id] != 2 for pair_id in pair_ids):
        raise ValueError("every blind pair must have exactly two media files")
    if len({(row.get("blind_id"), row.get("kind")) for row in rows}) != len(rows):
        raise ValueError("duplicate media kind within blind pair")

    seen_paths = set()
    content_types = Counter()
    durations = []
    for row in rows:
        if set(row) - PUBLIC_ROW_KEYS:
            raise ValueError("public media manifest contains non-public fields")
        kind = row.get("kind")
        content_type = row.get("content_type")
        if kind not in {"photo", "audio"}:
            raise ValueError(f"unsupported media kind {kind!r}")
        expected_prefix = "image/" if kind == "photo" else "audio/"
        if not isinstance(content_type, str) or not content_type.startswith(expected_prefix):
            raise ValueError("content type does not match media kind")
        if content_type not in MEDIA_SUFFIXES:
            raise ValueError(f"unsupported content type {content_type!r}")
        if row.get("metadata_stripped") is not True:
            raise ValueError(f"source metadata is not marked stripped for {row.get('blind_id')}")
        relative = Path(row.get("relative_path", ""))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("media path escapes review package")
        if relative.suffix.lower() != MEDIA_SUFFIXES[content_type]:
            raise ValueError("media extension does not match its content type")
        if str(relative) in seen_paths:
            raise ValueError("duplicate media path")
        seen_paths.add(str(relative))
        media_path = package_dir / relative
        if not media_path.is_file():
            raise ValueError(f"missing media file {relative}")
        if media_path.stat().st_size != row.get("bytes"):
            raise ValueError(f"byte count mismatch for {relative}")
        if _sha256(media_path) != row.get("sha256"):
            raise ValueError(f"SHA-256 mismatch for {relative}")
        content_types[content_type] += 1
        if decode_media and kind == "photo":
            from PIL import Image

            with Image.open(media_path) as image:
                image.verify()
            with Image.open(media_path) as image:
                if image.size != (row.get("width"), row.get("height")):
                    raise ValueError(f"image dimensions mismatch for {relative}")
                if image.getexif() or {
                    str(key).lower() for key in image.info
                } & FORBIDDEN_IMAGE_INFO_KEYS:
                    raise ValueError(f"descriptive image metadata remains in {relative}")
        elif decode_media:
            try:
                import av
            except ImportError as exc:
                raise RuntimeError(
                    "audio decode validation requires PyAV; install the optional 'av' package"
                ) from exc

            decoded_frames = 0
            decoded_samples = 0
            sample_rate = None
            with av.open(str(media_path)) as container:
                audio_streams = list(container.streams.audio)
                if not audio_streams:
                    raise ValueError(f"no audio stream in {relative}")
                metadata_keys = set(container.metadata)
                for stream in audio_streams:
                    metadata_keys.update(stream.metadata)
                if {key.lower() for key in metadata_keys} & FORBIDDEN_METADATA_KEYS:
                    raise ValueError(f"descriptive audio metadata remains in {relative}")
                for frame in container.decode(audio_streams[0]):
                    decoded_frames += 1
                    decoded_samples += frame.samples
                    sample_rate = frame.sample_rate
            if decoded_frames != row.get("decoded_frames"):
                raise ValueError(f"audio frame count mismatch for {relative}")
            if decoded_samples != row.get("decoded_samples"):
                raise ValueError(f"decoded audio sample count mismatch for {relative}")
            if sample_rate != row.get("sample_rate_hz"):
                raise ValueError(f"audio sample rate mismatch for {relative}")
            durations.append(float(row["duration_seconds"]))

    expected_files = {str((package_dir / path).resolve()) for path in seen_paths}
    actual_files = {
        str(path.resolve()) for path in (package_dir / "media").iterdir() if path.is_file()
    }
    if actual_files != expected_files:
        raise ValueError("review media directory contains missing or unlisted files")

    expected_ids = {f"pair-{index:03d}" for index in range(1, len(pair_ids) + 1)}
    if pair_ids != expected_ids:
        raise ValueError("blind IDs must be contiguous pair-NNN identifiers")
    sheets = []
    for sheet_path in sorted(package_dir.glob("reviewer-*.csv")):
        with sheet_path.open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        if {row.get("blind_id") for row in records} != pair_ids:
            raise ValueError(f"reviewer IDs differ in {sheet_path.name}")
        if any(any(value for key, value in row.items() if key != "blind_id") for row in records):
            raise ValueError(f"reviewer sheet is not blank: {sheet_path.name}")
        sheets.append(sheet_path.name)

    return {
        "status": "PASS",
        "blind_pairs": len(pair_ids),
        "media_files": len(rows),
        "total_bytes": sum(int(row["bytes"]) for row in rows),
        "content_type_counts": dict(sorted(content_types.items())),
        "reviewer_sheets": sheets,
        "decoded_audio_count": sum(1 for row in rows if row["kind"] == "audio")
        if decode_media
        else None,
        "audio_duration_seconds_min": min(durations) if durations else None,
        "audio_duration_seconds_max": max(durations) if durations else None,
        "media_manifest_sha256": _sha256(manifest_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            validate_package(args.package_dir, decode_media=not args.metadata_only),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
