from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def load_module():
    pytest.importorskip("torch")
    pytest.importorskip("requests")
    pytest.importorskip("PIL")
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/pretrained_reuse/extract_snapshot_serengeti_dinov2_event_features.py"
    )
    spec = importlib.util.spec_from_file_location("snapshot_dino_features", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_masked_image_blacks_only_bottom_fraction() -> None:
    module = load_module()
    from PIL import Image

    image = Image.new("RGB", (10, 10), (255, 100, 20))
    result = module.masked_image(image)
    assert result.getpixel((5, 0)) == (255, 100, 20)
    assert result.getpixel((5, 8)) == (0, 0, 0)


def test_explicit_cohort_hash_override_is_verified_before_use(tmp_path: Path) -> None:
    module = load_module()
    cohort = tmp_path / "cohort.json"
    cohort.write_text("{}", encoding="utf-8")
    digest = hashlib.sha256(cohort.read_bytes()).hexdigest()

    assert module.validate_cohort_hash(cohort, digest.upper()) == digest
    with pytest.raises(ValueError, match="hash mismatch"):
        module.validate_cohort_hash(cohort, "0" * 64)
    with pytest.raises(ValueError, match="64 hex"):
        module.validate_cohort_hash(cohort, "not-a-digest")


def test_event_rows_deduplicate_queries_and_reject_conflicting_media() -> None:
    module = load_module()
    cohort = {
        "folds": {
            "fit": {
                "queries": [
                    {"event_id": "e1", "site_id": "s1", "image_paths": ["a.jpg"]},
                    {"event_id": "e1", "site_id": "s1", "image_paths": ["a.jpg"]},
                ]
            }
        }
    }
    assert module.event_rows(cohort, "fit") == [
        {"event_id": "e1", "site_id": "s1", "image_paths": ["a.jpg"]}
    ]

    cohort["folds"]["fit"]["queries"][1]["image_paths"] = ["other.jpg"]
    try:
        module.event_rows(cohort, "fit")
    except ValueError as exc:
        assert "conflicting media metadata" in str(exc)
    else:
        raise AssertionError("conflicting event media must fail closed")


def test_media_identity_cannot_belong_to_multiple_events_or_folds() -> None:
    module = load_module()
    folds = {
        "fit": [{"event_id": "e1", "image_paths": ["a.jpg"]}],
        "development": [{"event_id": "e2", "image_paths": ["a.jpg"]}],
    }
    try:
        module.validate_unique_media_ownership(folds)
    except ValueError as exc:
        assert "media identity reused" in str(exc)
    else:
        raise AssertionError("cross-fold image identity must fail closed")


def test_resume_requires_a_matching_feature_receipt_and_hash(tmp_path: Path) -> None:
    module = load_module()
    fold_dir = tmp_path / "fit"
    fold_dir.mkdir()
    row = {"event_id": "e1", "site_id": "s1", "image_paths": ["a.jpg"]}
    features = np.zeros((257, 384), dtype=np.float16)
    feature_path = fold_dir / "e1.npy"
    np.save(feature_path, features, allow_pickle=False)
    receipt = {
        **row,
        "feature_shape": [257, 384],
        "feature_dtype": "float16",
        "feature_sha256": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        "media": [{"path": "a.jpg", "sha256": "x", "bytes": 1}],
    }
    (fold_dir / "e1.json").write_text(json.dumps(receipt), encoding="utf-8")

    loaded = module.load_existing_events(fold_dir, [row], resume=True)
    assert list(loaded) == ["e1"]
    with pytest.raises(FileExistsError):
        module.load_existing_events(fold_dir, [row], resume=False)

    receipt["feature_sha256"] = "0" * 64
    (fold_dir / "e1.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt failed validation"):
        module.load_existing_events(fold_dir, [row], resume=True)
