import hashlib
import json
from pathlib import Path
from urllib.request import Request

import pytest

from scripts.pretrained_reuse import audit_nlvr_conflict_renderings as audit


def _git_blob_oid(content: bytes) -> str:
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


class _Response:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self) -> bytes:
        return self.content


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ids = sorted(audit.EXPECTED_CONFLICT_IDS)
    rows = [
        {"identifier": identifier, "directory": "7", "label": "true"}
        for identifier in ids
    ]
    train_json = tmp_path / "train.json"
    train_json.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(
        audit, "PINNED_TRAIN_JSON_SHA256", audit._sha256_bytes(train_json.read_bytes())
    )

    entries = []
    contents: dict[str, bytes] = {}
    for identifier in ids:
        for permutation in range(6):
            relative = f"images/7/train-{identifier}-{permutation}.png"
            content = relative.encode("utf-8")
            contents[relative] = content
            entries.append(
                {
                    "path": relative,
                    "type": "blob",
                    "sha": _git_blob_oid(content),
                    "size": len(content),
                }
            )
    train_tree = tmp_path / "train-tree.json"
    train_tree.write_text(
        json.dumps({"sha": "pinned-tree", "truncated": False, "tree": entries}),
        encoding="utf-8",
    )
    monkeypatch.setattr(audit, "PINNED_TRAIN_TREE_SHA", "pinned-tree")

    receipt = tmp_path / "audit.json"
    conflicts = [
        {"sample_ids": [ids[index], ids[index + 1]]}
        for index in range(0, len(ids), 2)
    ]
    receipt.write_text(
        json.dumps(
            {
                "source": {"train_json_sha256": audit.PINNED_TRAIN_JSON_SHA256},
                "label_conflicts": conflicts,
            }
        ),
        encoding="utf-8",
    )
    return train_json, train_tree, receipt, contents


def test_fetches_only_frozen_conflict_permutations_and_checks_git_oids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_json, train_tree, receipt, contents = _fixture(tmp_path, monkeypatch)
    output = tmp_path / "output"
    calls: list[str] = []

    def opener(request: Request, *, timeout: int) -> _Response:
        assert timeout == 30
        relative = request.full_url.split("/nlvr/train/", 1)[1]
        calls.append(relative)
        return _Response(contents[relative.removeprefix("../")])

    result = audit.fetch_and_verify(train_json, train_tree, receipt, output, opener=opener)

    assert result["conflict_groups"] == 11
    assert result["sample_rows"] == 22
    assert result["image_files"] == 132
    assert len(calls) == 132
    assert (output / "rendering-integrity-receipt.json").is_file()
    with pytest.raises(FileExistsError):
        audit.fetch_and_verify(train_json, train_tree, receipt, output, opener=opener)


def test_rejects_incomplete_conflict_scope_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_json, train_tree, receipt, _ = _fixture(tmp_path, monkeypatch)
    audit_data = json.loads(receipt.read_text(encoding="utf-8"))
    audit_data["label_conflicts"].pop()
    receipt.write_text(json.dumps(audit_data), encoding="utf-8")
    called = False

    def opener(*_: object, **__: object) -> _Response:
        nonlocal called
        called = True
        return _Response(b"")

    with pytest.raises(ValueError, match="11 conflicts"):
        audit.fetch_and_verify(train_json, train_tree, receipt, tmp_path / "output", opener=opener)
    assert not called


def test_hash_mismatch_removes_staging_without_publishing_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_json, train_tree, receipt, contents = _fixture(tmp_path, monkeypatch)
    output = tmp_path / "output"
    first = next(iter(contents))

    def opener(request: Request, **_: object) -> _Response:
        relative = request.full_url.split("/nlvr/train/", 1)[1]
        content = contents[relative]
        return _Response(content + b"tampered" if relative == first else content)

    with pytest.raises(ValueError, match="size mismatch|Git blob hash mismatch"):
        audit.fetch_and_verify(train_json, train_tree, receipt, output, opener=opener)
    assert not output.exists()


def test_rejects_unpinned_training_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train_json, train_tree, receipt, _ = _fixture(tmp_path, monkeypatch)
    train_json.write_text(train_json.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        audit.fetch_and_verify(train_json, train_tree, receipt, tmp_path / "output")
