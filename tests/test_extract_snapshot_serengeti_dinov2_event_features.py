from __future__ import annotations

import importlib.util
from pathlib import Path

from PIL import Image

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/pretrained_reuse/extract_snapshot_serengeti_dinov2_event_features.py"
)
SPEC = importlib.util.spec_from_file_location("snapshot_dino_features", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_masked_image_blacks_only_bottom_fraction() -> None:
    image = Image.new("RGB", (10, 10), (255, 100, 20))
    result = MODULE.masked_image(image)
    assert result.getpixel((5, 0)) == (255, 100, 20)
    assert result.getpixel((5, 8)) == (0, 0, 0)


def test_event_rows_deduplicate_queries_and_reject_conflicting_media() -> None:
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
    assert MODULE.event_rows(cohort, "fit") == [
        {"event_id": "e1", "site_id": "s1", "image_paths": ["a.jpg"]}
    ]

    cohort["folds"]["fit"]["queries"][1]["image_paths"] = ["other.jpg"]
    try:
        MODULE.event_rows(cohort, "fit")
    except ValueError as exc:
        assert "conflicting media metadata" in str(exc)
    else:
        raise AssertionError("conflicting event media must fail closed")


def test_media_identity_cannot_belong_to_multiple_events_or_folds() -> None:
    folds = {
        "fit": [{"event_id": "e1", "image_paths": ["a.jpg"]}],
        "development": [{"event_id": "e2", "image_paths": ["a.jpg"]}],
    }
    try:
        MODULE.validate_unique_media_ownership(folds)
    except ValueError as exc:
        assert "media identity reused" in str(exc)
    else:
        raise AssertionError("cross-fold image identity must fail closed")
