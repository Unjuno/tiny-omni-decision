from __future__ import annotations

import io
import zipfile

import pytest

from scripts.pretrained_reuse.inspect_bsd35kcs_remote_audio_zip import HTTPRangeReader


class _FakeResponse:
    status = 206

    def __init__(self, payload: bytes, start: int, end: int, total: int):
        self._payload = payload
        self.headers = {"Content-Range": f"bytes {start}-{end}/{total}"}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self._payload


def test_remote_range_reader_supports_zip_central_directory(monkeypatch) -> None:
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("audio/cc0.wav", b"approved fixture")
        archive.writestr("audio/nc.wav", b"must not be selected")
    payload = archive_bytes.getvalue()
    requests: list[str] = []

    def fake_urlopen(request, timeout):
        assert timeout == 120
        value = request.get_header("Range")
        assert value is not None
        requests.append(value)
        start_text, end_text = value.removeprefix("bytes=").split("-")
        start, end = int(start_text), int(end_text)
        return _FakeResponse(payload[start : end + 1], start, end, len(payload))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    remote = HTTPRangeReader("https://example.test/audio.zip", len(payload))
    with zipfile.ZipFile(remote) as archive:
        assert archive.namelist() == ["audio/cc0.wav", "audio/nc.wav"]
        assert archive.getinfo("audio/cc0.wav").file_size == len(b"approved fixture")
    assert remote.requests >= 2
    assert remote.bytes_received < len(payload)
    assert requests


def test_remote_range_reader_fails_closed_on_server_ignoring_range(monkeypatch) -> None:
    class FullResponse(_FakeResponse):
        status = 200

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda request, timeout: FullResponse(b"x", 0, 0, 1),
    )
    remote = HTTPRangeReader("https://example.test/audio.zip", 1)
    with pytest.raises(OSError, match="did not honor Range"):
        remote.read(1)
