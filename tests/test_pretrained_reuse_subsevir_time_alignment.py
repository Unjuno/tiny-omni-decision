from datetime import datetime

import pytest

from scripts.pretrained_reuse.audit_subsevir_catalog_time_alignment import (
    audit_time_alignment,
    closest_catalog_offset_error_minutes,
    parse_cf_minutes_origin,
)


def test_parse_cf_minutes_origin_handles_naive_and_utc_values():
    assert parse_cf_minutes_origin("minutes since 2020-01-01 00:00:00") == datetime(
        2020, 1, 1
    )
    utc_origin = parse_cf_minutes_origin("minutes since 2020-01-01T00:00:00Z")
    assert utc_origin.utcoffset().total_seconds() == 0


def test_nearest_catalog_offset_uses_minute_tolerance():
    center = datetime(2020, 1, 1, 0, 10, 30)
    assert closest_catalog_offset_error_minutes(
        datetime(2020, 1, 1, 0, 5), center, [-5, 0, 5]
    ) == pytest.approx(0.5)


def test_audit_distinguishes_catalog_alignment_from_relative_frame_order():
    report = audit_time_alignment(
        event_ids=["storm-a"] * 3,
        sample_minutes=[0, 5, 10],
        units="minutes since 2020-01-01 00:00:00",
        catalog_rows={
            "storm-a": {
                "time_utc": "2020-01-01 00:10:00",
                "minute_offsets": "-10:-5:0",
            }
        },
        coordinate_sha256="fixture",
    )

    assert report["rows_with_cf_time_inside_catalog_minute_offsets"] == 3
    assert report["events_with_all_rows_inside_catalog_offsets"] == 1
    assert report["events_with_strict_5_minute_monotonic_coordinates"] == 1
    assert report["features_loaded"] is False
    assert report["labels_loaded"] is False


def test_audit_flags_absolute_time_mismatch_without_claiming_row_misalignment():
    report = audit_time_alignment(
        event_ids=["storm-a"] * 2,
        sample_minutes=[0, 5],
        units="minutes since 2020-01-01 00:00:00",
        catalog_rows={
            "storm-a": {
                "time_utc": "2020-01-01 12:00:00",
                "minute_offsets": "-5:0:5",
            }
        },
        coordinate_sha256="fixture",
    )

    assert report["rows_with_cf_time_inside_catalog_minute_offsets"] == 0
    assert report["events_with_strict_5_minute_monotonic_coordinates"] == 1
    assert "does not alone establish" in report["interpretation"]
