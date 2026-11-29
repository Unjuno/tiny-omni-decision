from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import audit_vizwiz_train_image_quality as module


def _row(image: str, label: int) -> dict:
    votes = 8 if label == 0 else 2
    return {
        "image": image,
        "question": "Is the object visible?",
        "answerable": label,
        "answer_type": "unanswerable" if label == 0 else "other",
        "answers": [
            {"answer": "unanswerable", "answer_confidence": "yes"}
            for _ in range(votes)
        ]
        + [
            {"answer": f"item {index}", "answer_confidence": "yes"}
            for index in range(10 - votes)
        ],
    }


def _write_jpeg(path: Path, value: int) -> bytes:
    array = np.full((12, 8, 3), value, dtype=np.uint8)
    array[:, 4:, :] = min(value + 30, 255)
    image = Image.fromarray(array, mode="RGB")
    image.save(path, format="JPEG")
    return path.read_bytes()


def test_image_quality_features_are_finite_and_fixed_definition() -> None:
    from io import BytesIO

    image = Image.new("L", (20, 10), 50)
    output = BytesIO()
    image.save(output, format="JPEG")

    features = module.image_quality_features(output.getvalue())

    assert features["width"] == 20
    assert features["height"] == 10
    assert features["aspect_ratio"] == 2.0
    assert all(np.isfinite(value) for value in features.values())
    assert features["mean_abs_gradient_96px"] == 0.0
    assert features["laplacian_variance_96px"] == 0.0


def test_train_audit_verifies_all_pins_reads_train_only_and_bootstraps_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    names = ["a.jpg", "b.jpg"]
    rows = [_row(names[0], 0), _row(names[1], 1)]
    train_path = source_dir / "train.jsonl"
    train_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    train_sha = hashlib.sha256(train_path.read_bytes()).hexdigest()
    image_bytes = {
        names[0]: _write_jpeg(source_dir / names[0], 20),
        names[1]: _write_jpeg(source_dir / names[1], 100),
    }
    image_sha = {name: hashlib.sha256(data).hexdigest() for name, data in image_bytes.items()}
    dimensions = {name: [8, 12] for name in names}
    archive_path = source_dir / "images.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in image_bytes.items():
            archive.writestr(f"train/{name}", data)
    archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    annotation_sha = "a" * 64
    etag = '"synthetic-etag"'
    identity_path = source_dir / "identity.json"
    identity_path.write_text(
        json.dumps(
            {
                "annotation_train_json_sha256": annotation_sha,
                "archive_sha256": archive_sha,
                "image_id_to_sha256": image_sha,
                "dimensions": dimensions,
            }
        ),
        encoding="utf-8",
    )
    identity_sha = hashlib.sha256(identity_path.read_bytes()).hexdigest()
    ordered_id_sha = hashlib.sha256("\n".join(names).encode()).hexdigest()
    split_path = source_dir / "split.json"
    split_path.write_text(
        json.dumps(
            {
                "source_train_json_sha256": annotation_sha,
                "publisher_validation_or_test_annotations_loaded": False,
                "publisher_test_annotations_used": False,
                "image_identity_manifest_sha256": identity_sha,
                "files": {"train.jsonl": {"sha256": train_sha}},
                "splits": {"train": {"ordered_image_ids_sha256": ordered_id_sha}},
            }
        ),
        encoding="utf-8",
    )
    split_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
    receipt_path = source_dir / "receipt.json"
    receipt_path.write_text(
        json.dumps({"bytes": archive_path.stat().st_size, "etag": etag, "sha256": archive_sha}),
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "EXPECTED_TRAIN_SHA256", train_sha)
    monkeypatch.setattr(module, "EXPECTED_SPLIT_SHA256", split_sha)
    monkeypatch.setattr(module, "EXPECTED_IDENTITY_SHA256", identity_sha)
    monkeypatch.setattr(module, "EXPECTED_ANNOTATION_SHA256", annotation_sha)
    monkeypatch.setattr(module, "EXPECTED_ARCHIVE_SHA256", archive_sha)
    monkeypatch.setattr(module, "EXPECTED_ARCHIVE_BYTES", archive_path.stat().st_size)
    monkeypatch.setattr(module, "EXPECTED_ARCHIVE_ETAG", etag)

    result = module.audit_train_image_quality(
        train_path,
        split_path,
        identity_path,
        receipt_path,
        archive_path,
        bootstrap_repeats=20,
    )

    assert result["rows"] == 2
    assert result["unique_exact_media_assets"] == 2
    assert result["connected_source_groups"] == 1
    assert result["publisher_validation_or_test_annotations_loaded"] is False
    assert result["by_answerability_label"]["0"]["rows"] == 1
    assert result["by_answerability_label"]["1"]["rows"] == 1
    assert len(
        result["label_0_minus_label_1_mean_differences"]["gray_mean_96px"][
            "connected_source_group_bootstrap_95pct_interval"
        ]
    ) == 2


def test_loader_rejects_validation_filename(tmp_path: Path) -> None:
    validation_path = tmp_path / "validation.jsonl"
    validation_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="train.jsonl"):
        module.load_jsonl(validation_path)
