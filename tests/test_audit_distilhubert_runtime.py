from __future__ import annotations

import hashlib

import pytest

from scripts import audit_distilhubert_runtime as audit


def test_sha256_file_hashes_content(tmp_path) -> None:
    path = tmp_path / "checkpoint.safetensors"
    path.write_bytes(b"pinned fixture")

    assert audit.sha256_file(path) == hashlib.sha256(b"pinned fixture").hexdigest()


def test_weight_verifier_fails_closed_on_wrong_pin(tmp_path, monkeypatch) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"not-the-pinned-checkpoint")
    monkeypatch.setattr(audit, "WEIGHT_BYTES", path.stat().st_size)
    monkeypatch.setattr(audit, "WEIGHT_SHA256", "0" * 64)

    with pytest.raises(ValueError, match="SHA-256"):
        audit.verify_weight_file(path)
