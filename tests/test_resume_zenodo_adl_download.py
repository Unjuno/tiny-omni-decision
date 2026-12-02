"""Tests for safe, pinned, resumable ADL archive downloads."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.pretrained_reuse.resume_zenodo_adl_download import resume_archive


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int, headers: dict[str, str]) -> None:
        super().__init__(body)
        self.status = status
        self.headers = headers


def make_record_file(data: bytes) -> dict[str, Any]:
    return {
        "key": "14_sweep.zip",
        "size": len(data),
        "checksum": f"md5:{hashlib.md5(data, usedforsecurity=False).hexdigest()}",
        "links": {"self": "https://example.test/14_sweep.zip"},
    }


def range_opener(data: bytes, *, status: int = 206, wrong_range: bool = False):
    def open_range(request, timeout=120):
        value = request.get_header("Range")
        start, end = map(int, value.removeprefix("bytes=").split("-"))
        returned_start = start + 1 if wrong_range else start
        body = data[returned_start : end + 1] if status == 206 else b""
        response_end = end - 1 if wrong_range else end
        return FakeResponse(
            body,
            status,
            {
                "Content-Range": f"bytes {returned_start}-{response_end}/{len(data)}",
                "Content-Length": str(len(body)),
            },
        )

    return open_range


def test_resume_appends_valid_range_and_records_hashes(tmp_path: Path) -> None:
    data = b"0123456789abcdef"
    partial = tmp_path / "14_sweep.zip.part"
    partial.write_bytes(data[:5])
    history = tmp_path / "history.jsonl"

    receipt = resume_archive(
        make_record_file(data),
        tmp_path,
        history,
        opener=range_opener(data),
    )

    assert (tmp_path / "14_sweep.zip").read_bytes() == data
    assert not partial.exists()
    assert receipt["status"] == "verified"
    assert receipt["sha256"] == hashlib.sha256(data).hexdigest()
    assert '"status":"verified"' in history.read_text(encoding="utf-8")


def test_refuses_server_that_ignores_range_without_appending(tmp_path: Path) -> None:
    data = b"0123456789abcdef"
    partial = tmp_path / "14_sweep.zip.part"
    partial.write_bytes(data[:5])

    with pytest.raises(RuntimeError, match="Range request not honored"):
        resume_archive(
            make_record_file(data),
            tmp_path,
            tmp_path / "history.jsonl",
            opener=range_opener(data, status=200),
        )

    assert partial.read_bytes() == data[:5]
    assert not (tmp_path / "14_sweep.zip").exists()


def test_refuses_mismatched_content_range_without_appending(tmp_path: Path) -> None:
    data = b"0123456789abcdef"
    partial = tmp_path / "14_sweep.zip.part"
    partial.write_bytes(data[:5])

    with pytest.raises(RuntimeError, match="Unexpected Content-Range"):
        resume_archive(
            make_record_file(data),
            tmp_path,
            tmp_path / "history.jsonl",
            opener=range_opener(data, wrong_range=True),
        )

    assert partial.read_bytes() == data[:5]
    assert not (tmp_path / "14_sweep.zip").exists()


def test_interrupted_range_retries_from_last_written_byte(tmp_path: Path) -> None:
    data = b"0123456789abcdef"
    partial = tmp_path / "14_sweep.zip.part"
    partial.write_bytes(data[:5])
    calls: list[tuple[int, int]] = []

    def interrupted(request, timeout=120):
        value = request.get_header("Range")
        start, end = map(int, value.removeprefix("bytes=").split("-"))
        calls.append((start, end))
        if len(calls) == 1:
            return FakeResponse(
                data[start : start + 3],
                206,
                {
                    "Content-Range": f"bytes {start}-{end}/{len(data)}",
                    "Content-Length": str(end - start + 1),
                },
            )
        return range_opener(data)(request, timeout)

    history = tmp_path / "history.jsonl"
    receipt = resume_archive(
        make_record_file(data), tmp_path, history, opener=interrupted
    )

    assert (tmp_path / "14_sweep.zip").read_bytes() == data
    assert not partial.exists()
    assert calls[0][0] == 5
    assert calls[1][0] == 8
    assert receipt["status"] == "verified"
    entries = [json.loads(line) for line in history.read_text().splitlines()]
    assert entries[-2]["status"] == "retry"
    assert entries[-1]["status"] == "verified"


def test_retry_exhaustion_preserves_partial_without_promoting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = bytes(range(64))
    partial = tmp_path / "14_sweep.zip.part"
    record_file = make_record_file(data)
    record_file["size"] = len(data)

    def short_response(request, timeout=120):
        value = request.get_header("Range")
        start, end = map(int, value.removeprefix("bytes=").split("-"))
        return FakeResponse(
            data[start : start + 1],
            206,
            {
                "Content-Range": f"bytes {start}-{end}/{len(data)}",
                "Content-Length": str(end - start + 1),
            },
        )

    monkeypatch.setattr(
        "scripts.pretrained_reuse.resume_zenodo_adl_download.time.sleep",
        lambda _seconds: None,
    )
    history = tmp_path / "history.jsonl"
    with pytest.raises(ConnectionError, match="Interrupted range body"):
        resume_archive(record_file, tmp_path, history, opener=short_response)

    assert partial.read_bytes() == data[:5]
    assert not (tmp_path / "14_sweep.zip").exists()
    entries = [json.loads(line) for line in history.read_text().splitlines()]
    assert [entry["status"] for entry in entries] == ["retry"] * 4 + ["failed"]


def test_rejects_bad_source_checksum_without_promoting_partial(tmp_path: Path) -> None:
    data = b"0123456789abcdef"
    record_file = make_record_file(data)
    record_file["checksum"] = "md5:" + "0" * 32

    with pytest.raises(ValueError, match="official MD5 mismatch"):
        resume_archive(
            record_file,
            tmp_path,
            tmp_path / "history.jsonl",
            opener=range_opener(data),
        )

    assert (tmp_path / "14_sweep.zip.part").read_bytes() == data
    assert not (tmp_path / "14_sweep.zip").exists()
