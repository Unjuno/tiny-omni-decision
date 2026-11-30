from __future__ import annotations

import copy

import pytest

from scripts.fetch_bridgedata_rss_review_payload import validate_review_plan


def sample_row(index: int = 0) -> dict:
    return {
        "sample_id": f"solo-{index:03d}",
        "episode": f"raw/rss/toykitchen6/session-{index}/traj{index}",
        "session": f"raw/rss/toykitchen6/session-{index}",
        "normalized_instruction_hash": f"instruction-{index}",
        "frame_count": 5,
    }


def plan(rows: list[dict]) -> dict:
    return {
        "schema": "bridgedata-rss-single-line-review-plan-v1",
        "sample_count": len(rows),
        "source": {"central_directory_sha256": "pinned-index"},
        "selected": rows,
    }


def test_review_plan_requires_pinned_hash_and_unique_groups() -> None:
    row = sample_row()
    validate_review_plan(plan([row]), {"central_directory_sha256": "pinned-index"})

    repeated_session = copy.deepcopy(row)
    repeated_session.update(sample_id="solo-001", episode="raw/rss/toykitchen6/other/traj1")
    repeated_text = copy.deepcopy(row)
    repeated_text.update(
        sample_id="solo-002",
        episode="raw/rss/toykitchen6/other2/traj2",
        session="raw/rss/toykitchen6/other2",
    )
    with pytest.raises(ValueError, match="duplicate session or normalized instruction"):
        validate_review_plan(
            plan([row, repeated_session]), {"central_directory_sha256": "pinned-index"}
        )
    with pytest.raises(ValueError, match="duplicate session or normalized instruction"):
        validate_review_plan(
            plan([row, repeated_text]), {"central_directory_sha256": "pinned-index"}
        )


def test_review_plan_fails_closed_on_source_or_cohort_mismatch() -> None:
    with pytest.raises(ValueError, match="central-directory hashes differ"):
        validate_review_plan(plan([sample_row()]), {"central_directory_sha256": "other"})

    row = sample_row()
    row["episode"] = row["episode"].replace("toykitchen6", "toykitchen7")
    with pytest.raises(ValueError, match="outside toykitchen6"):
        validate_review_plan(plan([row]), {"central_directory_sha256": "pinned-index"})


def test_review_plan_count_must_match_selection() -> None:
    review_plan = plan([sample_row()])
    review_plan["sample_count"] = 2
    with pytest.raises(ValueError, match="sample_count does not match"):
        validate_review_plan(review_plan, {"central_directory_sha256": "pinned-index"})
