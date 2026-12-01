"""Validate pinned FLEURS WAV headers and optionally inspect PCM sample quality."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import tarfile
from collections import Counter
from pathlib import Path

from scripts.pretrained_reuse.audit_fleurs_en_us_metadata import (
    DATASET,
    REVISION,
    read_tsv,
    sha256_file,
)

ARCHIVES = {
    "train": {
        "path": "data/en_us/audio/train.tar.gz",
        "bytes": 1_380_572_241,
        "sha256": "5f4491948c2bd29ac00f4b8afae2378f0a1dcdde4041b5cd284a80dff01fa9f5",
    },
    "dev": {
        "path": "data/en_us/audio/dev.tar.gz",
        "bytes": 171_250_900,
        "sha256": "2658fda72f199e12676ecac9415094667a4e14e149b146e568ea00b2a2f0954c",
    },
}
METADATA_HASHES = {
    "train": "3ccfc83672cc03a835143e325abb38b4163e3a21725bc1a7d1165bc309b95852",
    "dev": "9d57ee7e91e9d4c92edb39f6bbea668ef8dc2a3ff96eb510d5580b2ad05d17ec",
}


def _read_exact(stream, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated RIFF/WAVE header")
    return data


def read_wave_header(stream, member_size: int) -> dict:
    riff, riff_size, wave = struct.unpack("<4sI4s", _read_exact(stream, 12))
    if (riff, wave) != (b"RIFF", b"WAVE"):
        raise ValueError("member is not a little-endian RIFF/WAVE file")
    if riff_size + 8 != member_size:
        raise ValueError("RIFF length does not match archive member length")

    format_fields = None
    data_size = None
    bytes_scanned = 12
    while bytes_scanned + 8 <= member_size:
        chunk_id, chunk_size = struct.unpack("<4sI", _read_exact(stream, 8))
        bytes_scanned += 8
        if chunk_id == b"fmt ":
            if chunk_size < 16:
                raise ValueError("WAV fmt chunk is shorter than 16 bytes")
            fmt = _read_exact(stream, min(chunk_size, 64))
            bytes_scanned += min(chunk_size, 64)
            if chunk_size > len(fmt):
                stream.seek(chunk_size - len(fmt), 1)
                bytes_scanned += chunk_size - len(fmt)
            if chunk_size & 1:
                stream.seek(1, 1)
                bytes_scanned += 1
            tag, channels, sample_rate, _, block_align, bits_per_sample = struct.unpack(
                "<HHIIHH", fmt[:16]
            )
            if tag == 0xFFFE and len(fmt) >= 40:
                tag = struct.unpack_from("<H", fmt, 24)[0]
            format_fields = {
                "format_tag": tag,
                "channels": channels,
                "sample_rate_hz": sample_rate,
                "block_align_bytes": block_align,
                "bits_per_sample": bits_per_sample,
            }
        elif chunk_id == b"data":
            data_size = chunk_size
            break
        else:
            stream.seek(chunk_size + (chunk_size & 1), 1)
            bytes_scanned += chunk_size + (chunk_size & 1)

    if format_fields is None or data_size is None:
        raise ValueError("WAV header is missing fmt or data chunk")
    block_align = format_fields["block_align_bytes"]
    if block_align <= 0 or data_size % block_align:
        raise ValueError("WAV data chunk is not aligned to sample frames")
    if format_fields["channels"] <= 0 or format_fields["sample_rate_hz"] <= 0:
        raise ValueError("invalid WAV channel count or sample rate")
    format_fields["data_bytes"] = data_size
    format_fields["sample_frames"] = data_size // block_align
    return format_fields


def audit_archive(
    split: str,
    metadata_tsv: Path,
    archive_path: Path,
    *,
    decode_waveforms: bool = False,
) -> dict:
    if split not in ARCHIVES:
        raise ValueError("split must be train or dev; test is intentionally unsupported")
    if sha256_file(metadata_tsv) != METADATA_HASHES[split]:
        raise ValueError("metadata TSV does not match its pinned SHA-256")
    archive = ARCHIVES[split]
    if archive_path.stat().st_size != archive["bytes"]:
        raise ValueError("audio archive size differs from the pinned Hub LFS size")
    archive_hash = sha256_file(archive_path)
    if archive_hash != archive["sha256"]:
        raise ValueError("audio archive SHA-256 differs from the pinned Hub LFS OID")

    rows = read_tsv(metadata_tsv)
    expected: dict[str, int] = {}
    for row in rows:
        filename = str(row["file_name"])
        if filename in expected:
            raise ValueError("metadata TSV contains duplicate audio filenames")
        expected[filename] = int(row["num_samples"])

    headers: Counter[str] = Counter()
    member_names: set[str] = set()
    total_sample_frames = 0
    total_pcm_bytes = 0
    duration_seconds = 0.0
    pcm_hashes: Counter[str] = Counter()
    waveform_summary = {
        "samples": 0,
        "clips_with_nonfinite_samples": 0,
        "clips_with_only_zero_samples": 0,
        "samples_with_absolute_value_at_least_one": 0,
        "minimum_sample": None,
        "maximum_sample": None,
    }
    with tarfile.open(archive_path, mode="r:gz") as tar:
        members = tar.getmembers()
        files = [member for member in members if member.isfile()]
        if any(member.issym() or member.islnk() for member in members):
            raise ValueError("archive contains links; refusing unsafe extraction semantics")
        for member in files:
            filename = Path(member.name).name
            if filename in member_names:
                raise ValueError("archive contains duplicate basenames")
            member_names.add(filename)
            if filename not in expected:
                raise ValueError("archive contains a file absent from the pinned TSV")
            if not filename.casefold().endswith(".wav"):
                raise ValueError("pinned split archive contains a non-WAV file")
            stream = tar.extractfile(member)
            if stream is None:
                raise ValueError("could not read a WAV header from the archive")
            with stream:
                header = read_wave_header(stream, member.size)
                pcm = stream.read(header["data_bytes"]) if decode_waveforms else None
            if header["sample_frames"] != expected[filename]:
                raise ValueError("WAV sample frame count differs from the pinned TSV")
            if header["sample_rate_hz"] != 16_000:
                raise ValueError("WAV sample rate differs from the pinned 16 kHz schema")
            if decode_waveforms:
                if header["format_tag"] != 3 or header["bits_per_sample"] != 32:
                    raise ValueError("waveform inspection requires IEEE float32 WAV samples")
                import numpy as np

                if pcm is None:
                    raise ValueError("PCM payload was not read")
                if len(pcm) != header["data_bytes"]:
                    raise ValueError("truncated PCM payload")
                samples = np.frombuffer(pcm, dtype="<f4")
                if samples.size != header["sample_frames"] * header["channels"]:
                    raise ValueError("PCM sample count does not match WAV frame count")
                finite = np.isfinite(samples)
                waveform_summary["samples"] += int(samples.size)
                waveform_summary["clips_with_nonfinite_samples"] += int(not finite.all())
                if finite.any():
                    finite_samples = samples[finite]
                    minimum = float(finite_samples.min())
                    maximum = float(finite_samples.max())
                    current_min = waveform_summary["minimum_sample"]
                    current_max = waveform_summary["maximum_sample"]
                    waveform_summary["minimum_sample"] = (
                        minimum if current_min is None else min(current_min, minimum)
                    )
                    waveform_summary["maximum_sample"] = (
                        maximum if current_max is None else max(current_max, maximum)
                    )
                    waveform_summary["samples_with_absolute_value_at_least_one"] += int(
                        np.count_nonzero(np.abs(finite_samples) >= 1.0)
                    )
                    waveform_summary["clips_with_only_zero_samples"] += int(
                        np.max(np.abs(finite_samples)) == 0.0
                    )
                pcm_hashes[hashlib.sha256(pcm).hexdigest()] += 1
            headers[
                f"format_{header['format_tag']}_ch{header['channels']}_"
                f"{header['bits_per_sample']}bit"
            ] += 1
            total_sample_frames += header["sample_frames"]
            total_pcm_bytes += header["data_bytes"]
            duration_seconds += header["sample_frames"] / header["sample_rate_hz"]

    missing = set(expected) - member_names
    if missing:
        raise ValueError("one or more TSV audio filenames are missing from the archive")
    if len(files) != len(expected):
        raise ValueError("archive and TSV row counts differ")

    return {
        "schema_version": 1,
        "dataset": DATASET,
        "revision": REVISION,
        "split": split,
        "metadata_tsv_sha256": METADATA_HASHES[split],
        "archive_path_in_source": archive["path"],
        "archive_bytes": archive["bytes"],
        "archive_sha256": archive_hash,
        "audio_rows": len(expected),
        "wav_members": len(files),
        "missing_or_extra_members": 0,
        "wav_header_formats": dict(sorted(headers.items())),
        "sample_frames_total": total_sample_frames,
        "audio_duration_seconds_total": round(duration_seconds, 3),
        "audio_data_bytes_total": total_pcm_bytes,
        "waveform_samples_decoded": decode_waveforms,
        "waveform_summary": waveform_summary if decode_waveforms else None,
        "exact_duplicate_pcm_payloads": (
            sum(count - 1 for count in pcm_hashes.values()) if decode_waveforms else None
        ),
        "test_split_downloaded_or_read": False,
        "auditor_sha256": sha256_file(Path(__file__)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--metadata-tsv", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decode-waveforms", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit_archive(
        args.split,
        args.metadata_tsv,
        args.archive,
        decode_waveforms=args.decode_waveforms,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "split": result["split"],
                "audio_rows": result["audio_rows"],
                "wav_members": result["wav_members"],
                "wav_header_formats": result["wav_header_formats"],
                "audio_duration_seconds_total": result["audio_duration_seconds_total"],
                "waveform_summary": result["waveform_summary"],
                "exact_duplicate_pcm_payloads": result["exact_duplicate_pcm_payloads"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
