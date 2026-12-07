from scripts.audit_avatar_group_first_split import (
    assign_group_fold,
    connected_component_sizes,
    cross_fold_overlap_count,
)


def test_group_fold_assignment_is_deterministic_and_seeded() -> None:
    group = "source-video-group"
    assert assign_group_fold(group, seed=17, fold_count=5) == assign_group_fold(
        group, seed=17, fold_count=5
    )
    assert assign_group_fold(group, seed=17, fold_count=5) != assign_group_fold(
        group, seed=18, fold_count=5
    )


def test_connected_components_counts_hyperedges_and_isolated_nodes() -> None:
    assert connected_component_sizes(
        [["a", "b", "c"], ["c", "d"], ["e"], ["f", "g"]]
    ) == [4, 2, 1]


def test_cross_fold_overlap_count_detects_reused_members() -> None:
    assert cross_fold_overlap_count(
        [{"a", "b"}, {"b", "c"}, {"d"}]
    ) == 1
    assert cross_fold_overlap_count([{"a"}, {"b"}, {"c"}]) == 0


def test_group_assignment_rejects_invalid_fold_count() -> None:
    try:
        assign_group_fold("source-video-group", seed=17, fold_count=1)
    except ValueError as exc:
        assert "at least 2" in str(exc)
    else:
        raise AssertionError("fold_count below two must fail closed")
