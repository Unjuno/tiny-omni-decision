from __future__ import annotations

from scripts.pretrained_reuse.build_subsevir_source_group_split import build_split


def catalog_row(
    event_id: str,
    *,
    episode_id: str = "",
    time_utc: str = "2020-01-01 00:00:00",
    lat_min: float = 0.0,
    lat_max: float = 1.0,
    lon_min: float = 0.0,
    lon_max: float = 1.0,
) -> dict[str, str]:
    return {
        "id": event_id,
        "img_type": "vis",
        "time_utc": time_utc,
        "minute_offsets": "-120:-60:0:60:120",
        "episode_id": episode_id,
        "llcrnrlat": str(lat_min),
        "urcrnrlat": str(lat_max),
        "llcrnrlon": str(lon_min),
        "urcrnrlon": str(lon_max),
    }


def manifest(train: list[str], validation: list[str]) -> dict:
    groups = {"train": train, "validation": validation}
    windows = [
        {"event_id": event_id, "split": split, "sample_id": f"{event_id}:0", "target": 1}
        for split, event_ids in groups.items()
        for event_id in event_ids
    ]
    return {"split_group_ids": groups, "windows_sha256": "windows-hash", "windows": windows}


def test_excludes_train_event_touching_previously_exposed_validation_episode():
    result = build_split(
        manifest(["train-shared", "train-isolated"], ["old-validation"]),
        [
            catalog_row("train-shared", episode_id="same-storm"),
            catalog_row("old-validation", episode_id="same-storm"),
            catalog_row(
                "train-isolated",
                time_utc="2020-01-10 00:00:00",
                lat_min=20,
                lat_max=21,
                lon_min=20,
                lon_max=21,
            ),
        ],
    )

    assert (
        result["source_event_ids"]["original_train_excluded_due_to_group_touching_validation"] == 1
    )
    assigned = set(result["splits"]["train"]["event_ids"]) | set(
        result["splits"]["validation"]["event_ids"]
    )
    assert assigned == {"train-isolated"}
    assert "old-validation" not in assigned


def test_joins_overlapping_full_time_and_spatial_windows():
    result = build_split(
        manifest(["train-neighbor", "train-far"], ["old-validation"]),
        [
            catalog_row("train-neighbor"),
            catalog_row("old-validation", time_utc="2020-01-01 01:00:00"),
            catalog_row(
                "train-far",
                time_utc="2020-01-10 00:00:00",
                lat_min=20,
                lat_max=21,
                lon_min=20,
                lon_max=21,
            ),
        ],
    )

    assert result["grouping"]["components_touching_prior_validation"] == 1
    assert (
        result["source_event_ids"]["original_train_excluded_due_to_group_touching_validation"] == 1
    )


def test_fresh_split_is_deterministic_and_never_uses_old_validation_ids():
    train_ids = [f"train-{index}" for index in range(20)]
    old_validation = ["old-validation"]
    rows = [
        catalog_row(
            event_id,
            time_utc=f"2020-01-{index + 1:02d} 00:00:00",
            lat_min=float(index * 10),
            lat_max=float(index * 10 + 1),
            lon_min=float(index * 10),
            lon_max=float(index * 10 + 1),
        )
        for index, event_id in enumerate(train_ids)
    ]
    rows.append(
        catalog_row(
            "old-validation",
            time_utc="2020-02-01 00:00:00",
            lat_min=500,
            lat_max=501,
            lon_min=500,
            lon_max=501,
        )
    )
    source = manifest(train_ids, old_validation)

    first = build_split(source, rows)
    second = build_split(source, rows)

    assert first == second
    assert first["split_seed"] == 17
    all_new_ids = set(first["splits"]["train"]["event_ids"]) | set(
        first["splits"]["validation"]["event_ids"]
    )
    assert all_new_ids == set(train_ids)
    assert not (all_new_ids & set(old_validation))
    assert first["splits"]["train"]["group_count"] > 0
    assert first["splits"]["validation"]["group_count"] > 0
    assert set(first["splits"]["train"]["group_ids"]).isdisjoint(
        first["splits"]["validation"]["group_ids"]
    )


def test_rejects_duplicate_vis_catalog_records():
    source = manifest(["train"], ["validation"])
    duplicate = catalog_row("train")

    try:
        build_split(source, [duplicate, duplicate, catalog_row("validation")])
    except ValueError as exc:
        assert "multiple vis catalog rows" in str(exc)
    else:
        raise AssertionError("duplicate source ID should fail closed")
