from scripts.pretrained_reuse.screen_inat_av_birds_cc0 import (
    candidate_from_observation,
    observer_group_hash,
    select_unique_candidates,
    split_for_observer,
)


def observation(
    observation_id: int,
    user_id: int,
    taxon_id: int,
    photo_id: int,
    sound_id: int,
    *,
    license_code: str = "cc0",
) -> dict:
    return {
        "id": observation_id,
        "quality_grade": "research",
        "license_code": "cc0",
        "taxon": {"id": taxon_id, "name": f"species-{taxon_id}", "rank": "species"},
        "user": {"id": user_id, "login": "must-not-be-retained"},
        "photos": [
            {"id": photo_id, "license_code": license_code, "url": "https://example.test/photo"}
        ],
        "sounds": [
            {"id": sound_id, "license_code": "cc0", "file_url": "https://example.test/sound"}
        ],
    }


def empty_known() -> dict[str, set[str]]:
    return {
        "observation_id": set(),
        "photo_id": set(),
        "sound_id": set(),
        "observer_group_sha256": set(),
    }


def test_candidate_keeps_only_sanitized_cc0_fields():
    row = candidate_from_observation(observation(1, 10, 100, 200, 300), empty_known())
    assert row is not None
    assert row["observer_group_sha256"] == observer_group_hash(10)
    assert "login" not in row
    assert "photo_url" not in row
    assert "sound_url" not in row


def test_candidate_rejects_non_cc0_photo_and_known_observer():
    assert (
        candidate_from_observation(
            observation(1, 10, 100, 200, 300, license_code="by-nc"), empty_known()
        )
        is None
    )
    known = empty_known()
    known["observer_group_sha256"].add(observer_group_hash(10))
    assert candidate_from_observation(observation(1, 10, 100, 200, 300), known) is None


def test_selection_is_deterministic_and_keeps_observer_groups_in_one_split():
    group_hash = observer_group_hash(10)
    rows = [
        {
            "observation_id": "a",
            "taxon_id": 100,
            "photo_id": "p1",
            "sound_id": "s1",
            "observer_group_sha256": group_hash,
        },
        {
            "observation_id": "b",
            "taxon_id": 100,
            "photo_id": "p2",
            "sound_id": "s2",
            "observer_group_sha256": group_hash,
        },
        {
            "observation_id": "c",
            "taxon_id": 101,
            "photo_id": "p3",
            "sound_id": "s3",
            "observer_group_sha256": group_hash,
        },
    ]
    first, counts = select_unique_candidates(rows)
    second, _ = select_unique_candidates(list(reversed(rows)))
    assert first == second
    assert counts["observer_species_deduplicated"] == 2
    assert {row["split"] for row in first} == {split_for_observer(group_hash)}
    assert len({row["taxon_id"] for row in first}) == 2


def test_selection_drops_reused_media_identity():
    rows = [
        {
            "observation_id": "a",
            "taxon_id": 100,
            "photo_id": "same",
            "sound_id": "s1",
            "observer_group_sha256": observer_group_hash(10),
        },
        {
            "observation_id": "b",
            "taxon_id": 101,
            "photo_id": "same",
            "sound_id": "s2",
            "observer_group_sha256": observer_group_hash(11),
        },
    ]
    selected, counts = select_unique_candidates(rows)
    assert len(selected) == 1
    assert counts["rejected_reused_assets"] == 1
