import pytest

from scripts.audit_perception_mcqa_video_labels import select_blinded_rows


def _rows():
    return [
        {
            "sample_id": f"{reasoning}:{index}",
            "video_id": f"video-{index}",
            "reasoning_type": reasoning,
            "question": "What changed?",
            "options": ["left", "right", "same"],
            "target": index % 3,
        }
        for reasoning in ("descriptive", "predictive")
        for index in range(4)
    ]


def test_blinded_sample_is_reproducible_video_disjoint_and_target_remapped():
    rows = _rows()
    media = {
        row["video_id"]: {
            "media_path": f"D:/media/{row['video_id']}.mp4",
            "media_sha256": "a" * 64,
        }
        for row in rows
    }
    first, answer_key = select_blinded_rows(rows, media_by_video=media, per_reasoning_type=2)
    second, second_key = select_blinded_rows(rows, media_by_video=media, per_reasoning_type=2)
    assert first == second
    assert answer_key == second_key
    assert len({row["video_id"] for row in first}) == 4
    assert {row["reasoning_type"] for row in first} == {"descriptive", "predictive"}
    for review, key in zip(first, answer_key, strict=True):
        assert "target" not in review
        assert (
            review["options_shuffled"][key["blinded_target"]]
            == rows[
                int(review["sample_id"].split(":")[1])
                + (0 if review["reasoning_type"] == "descriptive" else 4)
            ]["options"][key["source_target"]]
        )


def test_blinded_sample_fails_closed_on_missing_media_or_too_few_groups():
    rows = _rows()
    with pytest.raises(ValueError, match="no media record"):
        select_blinded_rows(
            rows,
            media_by_video={"video-0": {"media_path": "x", "media_sha256": "a" * 64}},
            per_reasoning_type=1,
        )
    with pytest.raises(ValueError, match="only 2 unselected"):
        select_blinded_rows(
            rows[:2],
            media_by_video={"video-0": {"media_path": "x", "media_sha256": "a" * 64}},
            per_reasoning_type=3,
        )
