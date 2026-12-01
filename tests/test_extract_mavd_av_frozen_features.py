import importlib
import io
import wave

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("av")

pool_ast_temporal_tokens = importlib.import_module(
    "scripts.pretrained_reuse.extract_mavd_av_frozen_features"
).pool_ast_temporal_tokens
decode_audio_16khz_mono = importlib.import_module(
    "scripts.pretrained_reuse.extract_mavd_av_frozen_features"
).decode_audio_16khz_mono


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
