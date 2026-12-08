import pytest

from scripts.recompute_droid_scene_label_coverage import summarize_scene_ids


def test_scene_label_coverage_excludes_invalid_minus_one_sentinel():
    result = summarize_scene_ids(
        [1, 2, -1, 2, 3], raw_key_matches=4, expected_records=5
    )

    assert result["invalid_scene_id_minus_one_rows"] == 1
    assert result["valid_scene_id_rows"] == 4
    assert result["valid_scene_label_join_rows"] == 3
    assert result["valid_scene_label_join_rate"] == 0.75
    assert result["unique_scene_ids_including_sentinel"] == 4
    assert result["unique_valid_scene_ids"] == 3


@pytest.mark.parametrize(
    ("scene_ids", "raw_key_matches", "expected_records"),
    [([1], 1, 2), ([True], 1, 1), ([1, -1], 0, 2)],
)
def test_scene_label_coverage_rejects_inconsistent_inputs(
    scene_ids, raw_key_matches, expected_records
):
    with pytest.raises(ValueError):
        summarize_scene_ids(
            scene_ids,
            raw_key_matches=raw_key_matches,
            expected_records=expected_records,
        )
