import hashlib
import io
import struct
import tarfile

import pytest

from scripts.pretrained_reuse.audit_fleurs_audio_archive_headers import (
    ARCHIVES,
    METADATA_HASHES,
    audit_archive,
)
from scripts.pretrained_reuse.audit_fleurs_en_us_metadata import audit_metadata, read_tsv


def _row(sentence_id, file_name, transcript, samples=16_000, raw=None):
    return {
        "sentence_id": sentence_id,
        "file_name": file_name,
        "raw_transcription": raw or transcript,
        "transcription": transcript,
        "graphemes": " | ".join(transcript),
        "num_samples": samples,
        "gender": "FEMALE",
    }


def test_audio_readings_stay_grouped_by_sentence_and_cross_split_is_disjoint():
    result = audit_metadata(
        [_row(1, "a.wav", "A sentence.", raw="A sentence."), _row(1, "b.wav", "A sentence")],
        [_row(2, "c.wav", "Another sentence")],
    )

    assert result["train"]["audio_rows"] == 2
    assert result["train"]["unique_sentence_groups"] == 1
    assert result["train"]["sentence_groups_with_transcription_conflicts"] == 0
    assert result["cross_split_overlap"] == {
        "sentence_ids": 0,
        "audio_filenames": 0,
        "normalized_transcriptions": 0,
    }
    assert result["rows_have_speaker_identity"] is False


def test_sentence_level_text_conflict_is_reported_not_hidden():
    result = audit_metadata(
        [_row(1, "a.wav", "A sentence"), _row(1, "b.wav", "A different sentence")],
        [_row(2, "c.wav", "Another sentence")],
    )
    assert result["train"]["sentence_groups_with_transcription_conflicts"] == 1


def test_tsv_parser_fails_closed_on_missing_column_or_blank_field(tmp_path):
    malformed = tmp_path / "train.tsv"
    malformed.write_text("1\ta.wav\tA\ta\ta\t16000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 7"):
        read_tsv(malformed)

    malformed.write_text("1\ta.wav\tA\ta\ta\t16000\t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="blank required"):
        read_tsv(malformed)


def _float_wave(sample_frames=8, sample_rate=16_000):
    pcm = b"\x00" * (sample_frames * 4)
    fmt = struct.pack("<HHIIHH", 3, 1, sample_rate, sample_rate * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(pcm)) + pcm
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _write_test_tsv(path, rows):
    path.write_text(
        "".join(
            f"{sentence_id}\t{name}\tTranscript\ttranscript\tt r a n s c r i p t\t"
            f"{sample_frames}\tFEMALE\n"
            for sentence_id, name, sample_frames in rows
        ),
        encoding="utf-8",
    )


def _write_test_tar(path, members):
    with tarfile.open(path, "w:gz") as tar:
        for name, payload in members:
            entry = tarfile.TarInfo(name)
            entry.size = len(payload)
            tar.addfile(entry, io.BytesIO(payload))


def _patch_test_pins(monkeypatch, metadata_path, archive_path):
    monkeypatch.setitem(
        METADATA_HASHES,
        "train",
        hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
    )
    monkeypatch.setitem(
        ARCHIVES,
        "train",
        {
            "path": "test/train.tar.gz",
            "bytes": archive_path.stat().st_size,
            "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        },
    )


def test_float32_wav_headers_and_pcm_quality_match_pinned_metadata(tmp_path, monkeypatch):
    metadata = tmp_path / "train.tsv"
    archive = tmp_path / "train.tar.gz"
    _write_test_tsv(metadata, [(1, "a.wav", 8), (1, "b.wav", 8)])
    _write_test_tar(
        archive, [("audio/train/a.wav", _float_wave()), ("audio/train/b.wav", _float_wave())]
    )
    _patch_test_pins(monkeypatch, metadata, archive)

    result = audit_archive("train", metadata, archive, decode_waveforms=True)

    assert result["audio_rows"] == result["wav_members"] == 2
    assert result["wav_header_formats"] == {"format_3_ch1_32bit": 2}
    assert result["sample_frames_total"] == 16
    assert result["waveform_samples_decoded"] is True
    assert result["waveform_summary"]["samples"] == 16
    assert result["waveform_summary"]["clips_with_nonfinite_samples"] == 0
    assert result["exact_duplicate_pcm_payloads"] == 1


def test_wav_header_sample_count_mismatch_fails_closed(tmp_path, monkeypatch):
    metadata = tmp_path / "train.tsv"
    archive = tmp_path / "train.tar.gz"
    _write_test_tsv(metadata, [(1, "a.wav", 9)])
    _write_test_tar(archive, [("audio/train/a.wav", _float_wave(sample_frames=8))])
    _patch_test_pins(monkeypatch, metadata, archive)

    with pytest.raises(ValueError, match="sample frame count"):
        audit_archive("train", metadata, archive)


def test_wav_header_requires_pinned_sample_rate(tmp_path, monkeypatch):
    metadata = tmp_path / "train.tsv"
    archive = tmp_path / "train.tar.gz"
    _write_test_tsv(metadata, [(1, "a.wav", 8)])
    _write_test_tar(archive, [("audio/train/a.wav", _float_wave(8, sample_rate=8_000))])
    _patch_test_pins(monkeypatch, metadata, archive)

    with pytest.raises(ValueError, match="sample rate"):
        audit_archive("train", metadata, archive)
