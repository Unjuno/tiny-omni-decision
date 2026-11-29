from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from scripts import build_vizwiz_train_blinded_review as module


def _row(image: str, question: str, label: int, votes: int) -> dict:
    return {
        "image": image,
        "question": question,
        "answerable": label,
        "answer_type": "unanswerable" if label == 0 else "other",
        "answers": [
            {"answer": "unanswerable", "answer_confidence": "yes"}
            for _ in range(votes)
        ]
        + [
            {"answer": f"object {index}", "answer_confidence": "maybe"}
            for index in range(10 - votes)
        ],
    }


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    image_dir = tmp_path / "inputs"
    image_dir.mkdir(parents=True)
    names = [f"source-{index}.jpg" for index in range(7)]
    questions_and_labels = [
        ("single-zero-agree", 0, 6),
        ("single-zero-tie", 0, 5),
        ("single-zero-conflict", 0, 4),
        ("single-one-agree", 1, 4),
        ("single-one-tie", 1, 5),
        ("shared question", 0, 8),
        ("shared question", 1, 2),
    ]
    rows = []
    image_hashes = {}
    image_bytes_by_name = {}
    for index, (name, (question, label, votes)) in enumerate(
        zip(names, questions_and_labels, strict=True)
    ):
        row = _row(name, question, label, votes)
        rows.append(row)
        path = image_dir / name
        image = Image.new("RGB", (12, 8), (index * 20, 50, 80))
        image.save(path, format="JPEG")
        image_bytes = path.read_bytes()
        image_bytes_by_name[name] = image_bytes
        image_hashes[name] = hashlib.sha256(image_bytes).hexdigest()

    train_jsonl = image_dir / "train.jsonl"
    train_jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    train_sha = hashlib.sha256(train_jsonl.read_bytes()).hexdigest()
    archive_path = image_dir / "train.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, image_bytes in image_bytes_by_name.items():
            archive.writestr(f"train/{name}", image_bytes)
    archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    archive_bytes = archive_path.stat().st_size
    etag = '"test-etag"'
    annotation_sha = "a" * 64
    monkeypatch.setattr(module, "EXPECTED_ANNOTATION_SHA256", annotation_sha)
    monkeypatch.setattr(module, "EXPECTED_ARCHIVE_BYTES", archive_bytes)
    monkeypatch.setattr(module, "EXPECTED_ARCHIVE_ETAG", etag)
    monkeypatch.setattr(module, "EXPECTED_ARCHIVE_SHA256", archive_sha)

    identity_path = image_dir / "image-identities.json"
    identity_path.write_text(
        json.dumps(
            {
                "annotation_train_json_sha256": annotation_sha,
                "archive_sha256": archive_sha,
                "image_id_to_sha256": image_hashes,
            }
        ),
        encoding="utf-8",
    )
    identity_sha = hashlib.sha256(identity_path.read_bytes()).hexdigest()
    ids_sha = hashlib.sha256("\n".join(names).encode()).hexdigest()
    split_manifest_path = image_dir / "split-manifest.json"
    split_manifest_path.write_text(
        json.dumps(
            {
                "files": {"train.jsonl": {"sha256": train_sha}},
                "image_identity_manifest_sha256": identity_sha,
                "publisher_validation_or_test_annotations_loaded": False,
                "publisher_test_annotations_used": False,
                "source_train_json_sha256": annotation_sha,
                "splits": {"train": {"ordered_image_ids_sha256": ids_sha}},
            }
        ),
        encoding="utf-8",
    )
    receipt_path = image_dir / "receipt.json"
    receipt_path.write_text(
        json.dumps({"bytes": archive_bytes, "etag": etag, "sha256": archive_sha}),
        encoding="utf-8",
    )
    return train_jsonl, split_manifest_path, identity_path, receipt_path, archive_path


def test_builds_blinded_packet_and_separates_private_key(tmp_path, monkeypatch) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    packet_dir = tmp_path / "review-packet"
    key_dir = tmp_path / "private-key"

    manifest = module.build_review_packet(
        *paths,
        packet_dir,
        key_dir,
        seed=17,
        per_stratum=1,
        mixed_question_pairs=1,
    )

    assert manifest["items"] == 7
    assert manifest["publisher_validation_or_test_annotations_loaded"] is False
    assert manifest["raw_labels_or_crowd_answers_in_public_packet"] is False
    html_text = (packet_dir / "review.html").read_text(encoding="utf-8")
    assert "shared question" in html_text
    assert "source-" not in html_text
    assert "publisher_answerable_label" not in html_text
    assert "object 0" not in html_text
    response_rows = list(csv.DictReader((packet_dir / "responses.csv").open(encoding="utf-8-sig")))
    assert len(response_rows) == 7
    assert all(not row["visual_answerability"] for row in response_rows)
    key = json.loads((key_dir / "answer-key.json").read_text(encoding="utf-8"))
    assert key["status"] == "PRIVATE_DO_NOT_OPEN_UNTIL_RESPONSES_FROZEN"
    assert {card["publisher_answerable_label"] for card in key["cards"]} == {0, 1}
    assert len(list((packet_dir / "images").glob("*.jpg"))) == 7

    repeat_manifest = module.build_review_packet(
        *paths,
        tmp_path / "review-packet-repeat",
        tmp_path / "private-key-repeat",
        seed=17,
        per_stratum=1,
        mixed_question_pairs=1,
    )
    assert repeat_manifest == manifest
    assert (tmp_path / "private-key-repeat" / "answer-key.json").read_bytes() == (
        key_dir / "answer-key.json"
    ).read_bytes()


def test_refuses_validation_input_and_overwrite(tmp_path, monkeypatch) -> None:
    paths = list(_fixture(tmp_path, monkeypatch))
    validation_path = paths[0].with_name("validation.jsonl")
    validation_path.write_bytes(paths[0].read_bytes())
    packet_dir = tmp_path / "review-packet"
    key_dir = tmp_path / "private-key"

    with pytest.raises(ValueError, match="train.jsonl"):
        module.build_review_packet(
            validation_path,
            *paths[1:],
            packet_dir,
            key_dir,
            seed=17,
            per_stratum=1,
            mixed_question_pairs=1,
        )

    paths = _fixture(tmp_path / "new", monkeypatch)
    packet_dir.mkdir()
    with pytest.raises(FileExistsError, match="overwrite"):
        module.build_review_packet(
            *paths,
            packet_dir,
            tmp_path / "new-key",
            seed=17,
            per_stratum=1,
            mixed_question_pairs=1,
        )
