from __future__ import annotations

import pytest

from scripts.pretrained_reuse.select_bsd35kcs_label_audit_sample import select_sample


def _row(sound_id: str, label: str, uploader: str) -> dict[str, str]:
    return {"sound_id": sound_id, "class": label, "uploader": uploader}


def test_selection_is_order_independent_seeded_and_one_per_uploader_class() -> None:
    rows = [
        _row(f"{label}-{uploader}-{clip}", label, f"User-{uploader}")
        for label in ("fx-a", "ss-u")
        for uploader in range(25)
        for clip in range(3)
    ]
    selected = select_sample(rows, seed=17, per_class=20)
    reversed_selected = select_sample(list(reversed(rows)), seed=17, per_class=20)
    assert selected == reversed_selected
    assert len(selected) == 40
    assert all(
        len({row["uploader"] for row in selected if row["class"] == label}) == 20
        for label in ("fx-a", "ss-u")
    )
    assert len(select_sample(rows, seed=18, per_class=20)) == 40
    assert select_sample(rows, seed=18, per_class=20) != selected


def test_rare_class_uses_all_available_uploaders_and_clip_cap() -> None:
    rows = [_row(f"rare-{user}-{i}", "is-w", f"u{user}") for user in range(17) for i in range(2)]
    selected = select_sample(rows, seed=17, per_class=20)
    assert len(selected) == 17
    assert len({row["uploader"] for row in selected}) == 17


@pytest.mark.parametrize(
    "bad_row",
    [
        {"class": "fx-a", "uploader": "u1"},
        {"sound_id": "s1", "uploader": "u1"},
        {"sound_id": "s1", "class": "fx-a"},
    ],
)
def test_missing_group_identity_fails_closed(bad_row: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="require sound_id, class, and uploader"):
        select_sample([bad_row])


def test_invalid_policy_arguments_fail_closed() -> None:
    with pytest.raises(ValueError, match="seed must be nonnegative"):
        select_sample([_row("s1", "fx-a", "u1")], seed=-1)
    with pytest.raises(ValueError, match="per_class must be positive"):
        select_sample([_row("s1", "fx-a", "u1")], per_class=0)
