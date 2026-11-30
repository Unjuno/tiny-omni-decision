import pytest

from scripts.plan_bridgedata_rss_single_line_sample import select_single_line_sample


def make_record(index: int, *, session: int | None = None) -> tuple[dict, dict]:
    episode = f"raw/rss/toykitchen6/pick/00/2023-01-01_00-00-{index:02d}/raw/traj_group0/traj0"
    row = {
        "episode": episode,
        "session": (
            "raw/rss/toykitchen6/pick/00/session-"
            f"{session if session is not None else index}"
        ),
        "task_line_count": 1,
        "task_line_hashes": [f"line-{index}"],
        "combined_normalized_hash": f"text-{index}",
    }
    indexed = {
        "episode": episode,
        "frame_count": 8,
        "members": {name: {} for name in ("lang.txt", "obs_dict.pkl", "policy_out.pkl")},
        "frames": [],
    }
    return row, indexed


def test_single_line_selection_is_seeded_and_group_unique() -> None:
    pairs = [make_record(index) for index in range(10)]
    rows = [pair[0] for pair in pairs]
    indexed = {pair[1]["episode"]: pair[1] for pair in pairs}

    first = select_single_line_sample(rows, indexed, seed=61, sample_count=6)
    second = select_single_line_sample(rows, indexed, seed=61, sample_count=6)

    assert [row["episode"] for row in first] == [row["episode"] for row in second]
    assert len({row["session"] for row in first}) == 6
    assert len({row["normalized_instruction_hash"] for row in first}) == 6
    assert [row["sample_id"] for row in first] == [f"solo-{i:03d}" for i in range(6)]


def test_single_line_selection_fails_closed_if_unique_groups_are_too_small() -> None:
    pairs = [make_record(index, session=0) for index in range(4)]
    rows = [pair[0] for pair in pairs]
    indexed = {pair[1]["episode"]: pair[1] for pair in pairs}

    with pytest.raises(ValueError, match="requested 2 unique single-line samples, found 1"):
        select_single_line_sample(rows, indexed, seed=61, sample_count=2)


def test_single_line_selection_rejects_records_outside_audited_cohort() -> None:
    row, indexed_row = make_record(0)
    row["episode"] = row["episode"].replace("toykitchen6", "toykitchen7")
    indexed_row["episode"] = row["episode"]

    with pytest.raises(ValueError, match="escaped the audited toykitchen6 cohort"):
        select_single_line_sample([row], {row["episode"]: indexed_row}, sample_count=1)
