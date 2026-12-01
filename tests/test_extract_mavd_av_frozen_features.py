import hashlib
import importlib
import io
import json
import pathlib
import wave

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("av")

pool_ast_temporal_tokens = importlib.import_module(
    "scripts.pretrained_reuse.extract_mavd_av_frozen_features"
).pool_ast_temporal_tokens
feature_module = importlib.import_module(
    "scripts.pretrained_reuse.extract_mavd_av_frozen_features"
)
decode_audio_16khz_mono = feature_module.decode_audio_16khz_mono


def test_ast_frequency_time_grid_pools_to_ten_finite_time_bins():
    hidden = torch.randn(2, 1214, 768)
    pooled = pool_ast_temporal_tokens(hidden, bins=10)
    assert pooled.shape == (2, 10, 768)
    assert torch.isfinite(pooled).all()


def test_ast_temporal_pooling_fails_closed_on_unexpected_grid_or_bins():
    with pytest.raises(ValueError, match="unexpected AST patch token count"):
        pool_ast_temporal_tokens(torch.zeros(1, 1213, 32))
    with pytest.raises(ValueError, match="cannot exceed"):
        pool_ast_temporal_tokens(torch.zeros(1, 1214, 32), bins=102)


def test_audio_decode_resamples_stereo_wave_to_requested_mono_length():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(48_000)
        writer.writeframes(bytes(48_000 * 2 * 2))
    waveform = decode_audio_16khz_mono(buffer.getvalue(), expected_samples=16_000)
    assert waveform.shape == (16_000,)
    assert waveform.dtype == "float32"
    assert torch.isfinite(torch.from_numpy(waveform)).all()


def test_archive_verification_requires_matching_pinned_hashes(tmp_path: pathlib.Path):
    payload = b"pinned MAVD test fixture"
    archive = tmp_path / "audio_train.zip"
    archive.write_bytes(payload)
    expected = {
        "name": archive.name,
        "bytes": len(payload),
        "expected_md5": hashlib.md5(payload, usedforsecurity=False).hexdigest(),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    manifest = tmp_path / "download-manifest.json"
    all_files = [
        expected if name == archive.name else {
            "name": name,
            "bytes": 0,
            "expected_md5": hashlib.md5(b"", usedforsecurity=False).hexdigest(),
            "sha256": hashlib.sha256(b"").hexdigest(),
        }
        for name in sorted(feature_module.REQUIRED_MEDIA_ARCHIVES)
    ]
    manifest_data = {
        "source": "MAVD-traffic",
        "doi": "10.5281/zenodo.4741232",
        "version": "0.1.0",
        "license": "CC BY 4.0",
        "files": all_files,
    }
    manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
    paths = []
    for row in all_files:
        path = archive if row["name"] == archive.name else tmp_path / row["name"]
        if path != archive:
            path.write_bytes(b"")
        paths.append(path)
    receipts = feature_module.verify_download_manifest(paths, manifest)
    verified = next(row for row in receipts if row["path"] == str(archive))
    assert verified["sha256"] == expected["sha256"]
    next(row for row in all_files if row["name"] == archive.name)["expected_md5"] = "0" * 32
    manifest_data["files"] = all_files
    manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
    with pytest.raises(ValueError, match="official Zenodo MD5 mismatch"):
        feature_module.verify_download_manifest(paths, manifest)
