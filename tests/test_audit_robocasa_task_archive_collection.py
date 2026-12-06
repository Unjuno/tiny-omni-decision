"""Tests for cross-task RoboCasa identity aggregation."""

from scripts.audit_robocasa_task_archive_collection import compare_candidate_identities


def _audit(groups: set[str], videos: set[str], prior_groups: set[str]) -> dict:
    return {
        "scene_group_episode_counts": dict.fromkeys(groups, 1),
        "video_sha256s": sorted(videos),
        "scene_group_overlap_with_prior": dict.fromkeys(prior_groups, []),
    }


def test_collection_deduplicates_scenes_and_reports_pairwise_media_overlap() -> None:
    audits = {
        "choose": _audit({"1:1", "1:2"}, {"a", "b"}, {"1:2"}),
        "sort": _audit({"1:2", "2:1"}, {"b", "c"}, {"1:2"}),
        "steam": _audit({"3:4"}, {"d"}, set()),
    }

    result = compare_candidate_identities(audits)

    assert result["union_scene_group_count"] == 4
    assert result["scene_group_overlap_with_prior_count"] == 1
    assert result["fresh_scene_group_count"] == 3
    assert result["union_video_sha256_count"] == 4
    assert result["pairwise_candidate_overlap_pair_count"] == 1
    assert result["pairwise_candidate_overlaps"] == [
        {
            "left": "choose",
            "right": "sort",
            "scene_group_overlap": ["1:2"],
            "scene_group_overlap_count": 1,
            "exact_video_sha256_overlap_count": 1,
        }
    ]
