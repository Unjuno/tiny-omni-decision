from __future__ import annotations

from scripts.audit_crema_d_train_vote_schema import (
    actor_from_clip_name,
    split_actor_ids,
    summarize_train_rows,
)


def test_actor_split_is_deterministic_and_disjoint() -> None:
    actor_ids = {f"{value:04d}" for value in range(1000, 1091)}
    first = split_actor_ids(actor_ids)
    second = split_actor_ids(reversed(sorted(actor_ids)))

    assert first == second
    assert tuple(len(first[name]) for name in ("train", "validation", "evaluation")) == (
        64,
        9,
        18,
    )
    assert not first["train"] & first["validation"]
    assert not first["train"] & first["evaluation"]
    assert not first["validation"] & first["evaluation"]


def test_actor_id_is_taken_from_filename_prefix() -> None:
    assert actor_from_clip_name("1001_IEO_HAP_MD.flv") == "1001"
    assert actor_from_clip_name("practice_clip.flv") is None


def test_nontrain_label_columns_are_not_accessed() -> None:
    class GuardedRow(dict):
        def get(self, key, default=None):
            if key in {"respEmo", "queryType"} and self["clipName"].startswith("2000_"):
                raise AssertionError("nontrain labels were accessed")
            return super().get(key, default)

    result = summarize_train_rows(
        [
            GuardedRow(clipName="1000_IEO_HAP_MD.flv", respEmo="A", queryType="1"),
            GuardedRow(clipName="1000_IEO_HAP_MD.flv", respEmo="N", queryType="1"),
            GuardedRow(clipName="2000_IEO_HAP_MD.flv", respEmo="N", queryType="3"),
        ],
        {"1000"},
    )

    assert result["train_response_rows"] == 2
    assert result["nontrain_rows_skipped_before_label_access"] == 1
    assert result["label_code_counts_by_query_type"] == {"1": {"A": 1, "N": 1}}
    assert result["per_clip_rater_support_and_disagreement"]["1"][
        "ratings_per_clip_min"
    ] == 2
