from __future__ import annotations

import pytest

from scripts.pretrained_reuse.audit_subsevir_episode_overlap import audit_catalog_rows


def rows(event_id: str, episode_id: str) -> list[dict[str, str]]:
    return [
        {
            "id": event_id,
            "img_type": image_type,
            "episode_id": episode_id,
            "event_id": "",
        }
        for image_type in ("vis", "ir069", "ir107", "vil", "lght")
    ]


def test_detects_noaa_episode_spanning_frozen_train_and_validation():
    result = audit_catalog_rows(
        {"train": ["train-event"], "validation": ["val-event"]},
        rows("train-event", "storm-1") + rows("val-event", "storm-1"),
    )

    assert result["cross_split_noaa_episode_ids"] == ["storm-1"]
    assert result["train_event_ids_in_cross_split_episodes"] == 1
    assert result["validation_event_ids_in_cross_split_episodes"] == 1
    assert result["catalog_sensor_rows"] == 10


def test_keeps_missing_episode_ids_unknown_and_counts_by_split():
    result = audit_catalog_rows(
        {"train": ["train-event"], "validation": ["val-event"]},
        rows("train-event", "") + rows("val-event", "storm-1"),
    )

    assert result["cross_split_noaa_episode_count"] == 0
    assert result["event_ids_without_noaa_episode_id"] == {"train": 1, "validation": 0}


def test_rejects_event_id_crossing_the_frozen_split():
    with pytest.raises(ValueError, match="cross splits"):
        audit_catalog_rows(
            {"train": ["same"], "validation": ["same"]},
            rows("same", "storm-1"),
        )


def test_rejects_duplicate_event_ids_inside_a_split():
    with pytest.raises(ValueError, match="must not contain duplicates"):
        audit_catalog_rows(
            {"train": ["train-event", "train-event"], "validation": ["val-event"]},
            rows("train-event", "storm-1") + rows("val-event", "storm-2"),
        )


def test_rejects_incomplete_sensor_metadata():
    with pytest.raises(ValueError, match="five sensor rows"):
        audit_catalog_rows(
            {"train": ["train-event"], "validation": ["val-event"]},
            rows("train-event", "storm-1")[:-1] + rows("val-event", "storm-2"),
        )


def test_rejects_inconsistent_noaa_episode_across_sensors():
    bad_rows = rows("train-event", "storm-1")
    bad_rows[0]["episode_id"] = "storm-2"
    with pytest.raises(ValueError, match="identity fields disagree"):
        audit_catalog_rows(
            {"train": ["train-event"], "validation": ["val-event"]},
            bad_rows + rows("val-event", "storm-3"),
        )
