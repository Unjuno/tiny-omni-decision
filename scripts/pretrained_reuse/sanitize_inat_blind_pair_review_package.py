"""Strip descriptive media metadata while preserving source bytes privately."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from PIL import Image, ImageOps


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pyav():
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(
            "audio sanitization requires PyAV; install the optional 'av' package"
        ) from exc
    return av


def _pixel_digest(path: Path) -> tuple[str, int, int]:
    with Image.open(path) as image:
        normalized = ImageOps.exif_transpose(image).convert("RGB")
        width, height = normalized.size
        digest = hashlib.sha256()
        digest.update(f"RGB:{width}x{height}:".encode())
        digest.update(normalized.tobytes())
        return digest.hexdigest(), width, height


def _packet_digest(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    packet_count = 0
    with _pyav().open(str(path)) as container:
        streams = list(container.streams.audio)
        if not streams:
            raise ValueError(f"no audio stream in {path}")
        for packet in container.demux(streams[0]):
            if packet.dts is None:
                continue
            digest.update(bytes(packet))
            packet_count += 1
    return digest.hexdigest(), packet_count


def _audio_decode_summary(path: Path) -> dict:
    decoded_frames = 0
    decoded_samples = 0
    sample_rate = None
    channels = None
    with _pyav().open(str(path)) as container:
        streams = list(container.streams.audio)
        if not streams:
            raise ValueError(f"no audio stream in {path}")
        for frame in container.decode(streams[0]):
            decoded_frames += 1
            decoded_samples += frame.samples
            sample_rate = frame.sample_rate
            channels = len(frame.layout.channels)
    if not decoded_frames or not sample_rate:
        raise ValueError(f"audio decode yielded no frames in {path}")
    return {
        "decoded_frames": decoded_frames,
        "decoded_samples": decoded_samples,
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "duration_seconds": decoded_samples / sample_rate,
    }


def _remux_without_descriptive_tags(source: Path, destination: Path) -> dict:
    source_packet_hash, source_packet_count = _packet_digest(source)
    technical_container_keys = {
        "major_brand",
        "minor_version",
        "compatible_brands",
        "iTunSMPB",
    }
    av = _pyav()
    with av.open(str(source)) as input_container:
        input_streams = list(input_container.streams.audio)
        if not input_streams:
            raise ValueError(f"no audio stream in {source}")
        with av.open(str(destination), mode="w") as output_container:
            output_stream = output_container.add_stream_from_template(input_streams[0])
            output_container.metadata.clear()
            output_container.metadata.update(
                {
                    key: value
                    for key, value in input_container.metadata.items()
                    if key in technical_container_keys
                }
            )
            output_stream.metadata.clear()
            for packet in input_container.demux(input_streams[0]):
                if packet.dts is None:
                    continue
                packet.stream = output_stream
                output_container.mux(packet)
    output_packet_hash, output_packet_count = _packet_digest(destination)
    if (source_packet_hash, source_packet_count) != (
        output_packet_hash,
        output_packet_count,
    ):
        raise ValueError("remux changed encoded audio packet payloads")
    return {
        "encoded_packet_payload_sha256": source_packet_hash,
        "encoded_packet_count": source_packet_count,
        **_audio_decode_summary(destination),
    }


def sanitize_package(
    package_dir: Path, output_dir: Path, restricted_raw_dir: Path
) -> dict:
    manifest_path = package_dir / "media-manifest.json"
    original_manifest_sha = _sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_dir = restricted_raw_dir / "raw-media"
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_media_dir = output_dir / "media"
    output_media_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("review-instructions-ja.md", "reviewer-1.csv", "reviewer-2.csv"):
        source_file = package_dir / filename
        if source_file.is_file():
            shutil.copy2(source_file, output_dir / filename)
    private_rows = []
    public_rows = []
    for row in manifest["rows"]:
        source = package_dir / row["relative_path"]
        raw = raw_dir / source.name
        if raw.exists():
            if _sha256(raw) != row["sha256"]:
                raise ValueError(f"restricted raw file already exists with different bytes: {raw}")
        else:
            shutil.copy2(source, raw)
        private = {
            "blind_id": row["blind_id"],
            "kind": row["kind"],
            "raw_relative_path": str(raw),
            "raw_sha256": _sha256(raw),
            "raw_bytes": raw.stat().st_size,
            "removed_descriptive_metadata": True,
        }
        if row["kind"] == "photo":
            with Image.open(source) as image:
                normalized = ImageOps.exif_transpose(image).convert("RGB")
                source_pixels = normalized.tobytes()
                width, height = normalized.size
                normalized_sha = hashlib.sha256(
                    f"RGB:{width}x{height}:".encode() + source_pixels
                ).hexdigest()
            destination = output_media_dir / f"{row['blind_id']}.png"
            temporary = destination.with_name(destination.stem + ".sanitized.png")
            normalized.save(temporary, format="PNG", optimize=False)
            with Image.open(temporary) as verify:
                verify.load()
                pixel_mismatch = (
                    verify.size != (width, height)
                    or verify.convert("RGB").tobytes() != source_pixels
                )
                if pixel_mismatch:
                    raise ValueError(f"pixel values changed while sanitizing {source.name}")
                image_info_keys = {str(key).lower() for key in verify.info}
                if verify.getexif() or image_info_keys & {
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
                }:
                    raise ValueError(f"image metadata remains after sanitizing {source.name}")
            os.replace(temporary, destination)
            public_rows.append(
                {
                    "blind_id": row["blind_id"],
                    "kind": "photo",
                    "relative_path": f"media/{destination.name}",
                    "sha256": _sha256(destination),
                    "bytes": destination.stat().st_size,
                    "content_type": "image/png",
                    "width": width,
                    "height": height,
                    "format": "PNG",
                    "metadata_stripped": True,
                }
            )
            private["normalized_rgb_sha256_preserved"] = normalized_sha
        else:
            destination = output_media_dir / source.name
            temporary = destination.with_name(destination.stem + ".sanitized" + destination.suffix)
            audio = _remux_without_descriptive_tags(source, temporary)
            os.replace(temporary, destination)
            metadata_keys = set()
            with _pyav().open(str(destination)) as container:
                metadata_keys.update(container.metadata)
                for stream in container.streams.audio:
                    metadata_keys.update(stream.metadata)
            forbidden = {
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
            if {key.lower() for key in metadata_keys} & forbidden:
                raise ValueError(f"descriptive audio tags remain in {destination.name}")
            audio_public = {
                key: value
                for key, value in audio.items()
                if key not in {"encoded_packet_payload_sha256", "encoded_packet_count"}
            }
            public_rows.append(
                {
                    "blind_id": row["blind_id"],
                    "kind": "audio",
                    "relative_path": f"media/{destination.name}",
                    "sha256": _sha256(destination),
                    "bytes": destination.stat().st_size,
                    "content_type": row["content_type"],
                    **audio_public,
                    "metadata_stripped": True,
                }
            )
            private.update(audio)
            private["remaining_generic_metadata_keys"] = sorted(metadata_keys)
        private_rows.append(private)
    public_manifest = {
        "format": "inat_blind_review_media_manifest_v1",
        "selection_seed": manifest.get("selection_seed", 17),
        "rows": sorted(public_rows, key=lambda item: (item["blind_id"], item["kind"])),
        "media_file_count": len(public_rows),
        "total_bytes": sum(row["bytes"] for row in public_rows),
        "source_labels_or_ids_included": False,
        "descriptive_metadata_stripped": True,
    }
    output_manifest_path = output_dir / "media-manifest.json"
    output_manifest_path.write_text(
        json.dumps(public_manifest, indent=2) + "\n", encoding="utf-8"
    )
    private_manifest = {
        "format": "inat_blind_review_private_sanitization_receipt_v1",
        "original_public_manifest_sha256": original_manifest_sha,
        "rows": private_rows,
    }
    private_path = restricted_raw_dir / "sanitization-receipt.json"
    private_path.parent.mkdir(parents=True, exist_ok=True)
    private_path.write_text(json.dumps(private_manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "PASS",
        "blind_pairs": len({row["blind_id"] for row in public_rows}),
        "media_files": len(public_rows),
        "sanitized_total_bytes": public_manifest["total_bytes"],
        "public_manifest_sha256": _sha256(output_manifest_path),
        "private_receipt_sha256": _sha256(private_path),
        "source_media_bytes_preserved_privately": sum(
            row["raw_bytes"] for row in private_rows
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_package_dir", type=Path)
    parser.add_argument("sanitized_package_dir", type=Path)
    parser.add_argument("restricted_raw_dir", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            sanitize_package(
                args.source_package_dir,
                args.sanitized_package_dir,
                args.restricted_raw_dir,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
