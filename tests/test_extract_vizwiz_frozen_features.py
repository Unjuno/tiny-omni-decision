import hashlib
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from scripts.extract_vizwiz_frozen_features import (
    _encode_split_rows,
    _extract_image_features,
    _extract_question_features,
    _load_rows,
)  # noqa: E402


class _Batch(dict):
    def to(self, device):
        return _Batch({key: value.to(device) for key, value in self.items()})


class _ImageProcessor:
    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        return _Batch(pixel_values=torch.zeros(len(images), 3, 224, 224))


class _ImageModel(torch.nn.Module):
    def forward(self, pixel_values):
        features = torch.zeros(len(pixel_values), 257, 384)
        features[:, 0, 0] = 1
        return SimpleNamespace(last_hidden_state=features)


class _Tokenizer:
    def __call__(self, texts, **kwargs):
        assert kwargs["truncation"] is True
        return _Batch(
            input_ids=torch.zeros(len(texts), 3, dtype=torch.long),
            attention_mask=torch.ones(len(texts), 3, dtype=torch.long),
        )


class _TextModel(torch.nn.Module):
    def forward(self, input_ids, attention_mask):
        features = torch.zeros(len(input_ids), input_ids.shape[1], 384)
        features[:, 0, 0] = 2
        return SimpleNamespace(last_hidden_state=features)


def test_extract_image_features_reads_only_pinned_annotated_assets(tmp_path):
    image_path = tmp_path / "one.jpg"
    Image.new("RGB", (8, 8), "red").save(image_path, format="JPEG")
    payload = image_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    archive_path = tmp_path / "images.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train/one.jpg", payload)
        archive.writestr("train/unannotated.jpg", b"must not be read")

    with zipfile.ZipFile(archive_path) as archive:
        hashes, features = _extract_image_features(
            archive=archive,
            identities={"image_id_to_sha256": {"one.jpg": digest}},
            image_processor=_ImageProcessor(),
            model=_ImageModel(),
            device=torch.device("cpu"),
            batch_size=1,
        )

    assert hashes == [digest]
    assert features.shape == (1, 17, 384)
    assert features.dtype == np.float16
    assert np.isfinite(features).all()


def test_extract_image_features_rejects_identity_mismatch(tmp_path):
    image_path = tmp_path / "one.jpg"
    Image.new("RGB", (8, 8), "blue").save(image_path, format="JPEG")
    archive_path = tmp_path / "images.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(image_path, "train/one.jpg")

    with zipfile.ZipFile(archive_path) as archive, pytest.raises(
        ValueError, match="identity changed"
    ):
        _extract_image_features(
            archive=archive,
            identities={"image_id_to_sha256": {"one.jpg": "0" * 64}},
            image_processor=_ImageProcessor(),
            model=_ImageModel(),
            device=torch.device("cpu"),
            batch_size=1,
        )


def test_extract_question_features_returns_finite_cls_vectors():
    hashes, features = _extract_question_features(
        questions=["first", "second"],
        tokenizer=_Tokenizer(),
        model=_TextModel(),
        device=torch.device("cpu"),
        batch_size=1,
        max_length=16,
    )

    assert hashes == sorted(hashlib.sha256(x.encode()).hexdigest() for x in ["first", "second"])
    assert features.shape == (2, 384)
    assert features.dtype == np.float16
    assert np.isfinite(features).all()


def test_load_rows_rejects_invalid_binary_labels(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        '{"question":"q","answerable":2,"image":"one.jpg"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid Decision target"):
        _load_rows(path)


def test_split_encoding_keeps_question_group_and_crowd_ambiguity():
    answers = [{"answer": "unanswerable"}] * 5 + [{"answer": "item"}] * 5
    encoded = _encode_split_rows(
        [
            {
                "question": "What is shown?",
                "image": "one.jpg",
                "answerable": 1,
                "answer_type": "other",
                "answers": answers,
            }
        ],
        image_hashes={"one.jpg": "a" * 64},
        image_index={"a" * 64: 0},
        question_index={hashlib.sha256(b"What is shown?").hexdigest(): 0},
    )

    assert encoded["image_index"].tolist() == [0]
    assert encoded["question_index"].tolist() == [0]
    assert encoded["crowd_unanswerable_votes"].tolist() == [5]
    assert encoded["crowd_status"].tolist() == [2]
    assert len(encoded["question_group_sha256"][0]) == 64
