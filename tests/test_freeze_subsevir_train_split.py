from datetime import datetime, timedelta

import numpy as np
import pytest

from scripts.pretrained_reuse.audit_subsevir_train_preflight import (
    binary_target_from_spatial_class,
)
from scripts.pretrained_reuse.freeze_subsevir_train_split import (
    EventMetadata,
    assign_group_splits,
    build_source_groups,
)


def _event(
    event_id: str,
    *,
    hours: int,
    episode_id: str = "",
    lat: tuple[float, float] = (30.0, 32.0),
    lon: tuple[float, float] = (-100.0, -98.0),
) -> EventMetadata:
    center = datetime(2020, 1, 1) + timedelta(hours=hours)
    return EventMetadata(
        event_id=event_id,
        episode_id=episode_id,
        start_time=center - timedelta(hours=2),
        end_time=center + timedelta(hours=2),
        center_time=center,
        latitude_min=lat[0],
        latitude_max=lat[1],
        longitude_min=lon[0],
        longitude_max=lon[1],
    )


def test_source_groups_join_episode_and_near_time_spatial_overlap():
    events = [
        _event("a", hours=0, episode_id="episode-1"),
        _event("b", hours=30, episode_id="episode-1", lat=(50.0, 52.0)),
        _event("c", hours=10),
        _event("d", hours=30, lat=(50.0, 52.0), lon=(-80.0, -78.0)),
    ]

    groups = build_source_groups(events, max_time_gap_hours=4, spatial_gap_degrees=0)

    assert groups == [["a", "b"], ["c"], ["d"]]


def test_spatially_separate_windows_do_not_join_by_time_alone():
    events = [
        _event("west", hours=0, lat=(30.0, 32.0), lon=(-120.0, -118.0)),
        _event("east", hours=1, lat=(30.0, 32.0), lon=(-80.0, -78.0)),
    ]

    assert build_source_groups(events) == [["east"], ["west"]]


def test_group_split_is_deterministic_and_never_splits_members():
    groups = [["a", "b"], ["c"], ["d", "e"], ["f"], ["g"]]

    first = assign_group_splits(groups, seed=17)
    second = assign_group_splits(groups, seed=17)

    assert first == second
    for group in groups:
        assert len({first[event_id] for event_id in group}) == 1


def test_binary_lightning_target_comes_from_spatial_class_mask():
    labels = np.zeros((3, 2, 2), dtype=np.int8)
    labels[1, 0, 1] = 1
    labels[2, :, :] = 1

    np.testing.assert_array_equal(binary_target_from_spatial_class(labels), [0, 1, 1])


def test_binary_lightning_target_rejects_nonbinary_or_wrong_rank_labels():
    with pytest.raises(ValueError, match="binary"):
        binary_target_from_spatial_class(np.asarray([[[0, 2]]]))
    with pytest.raises(ValueError, match="shape"):
        binary_target_from_spatial_class(np.asarray([0, 1]))
