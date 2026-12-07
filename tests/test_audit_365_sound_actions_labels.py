from __future__ import annotations

import pytest

from scripts.audit_365_sound_actions_labels import (
    _free_marginal_kappa_including_unknown,
    _nominal_agreement,
    _tag_overlap_summary,
    derive_consensus,
)


def test_consensus_uses_two_substantive_votes_and_ignores_unknown_abstention() -> None:
    assert derive_consensus(["impulse", "impulsive", "unknown"]) == ("impulsive", 2)
    assert derive_consensus(["impulse", "sustain", "iterative"]) == ("unknown", 1)


def test_consensus_returns_publisher_canonical_type_names() -> None:
    assert derive_consensus(["sustained", "sustain", "iterative"]) == ("sustained", 2)


def test_nominal_alpha_handles_perfect_and_no_pairwise_agreement() -> None:
    perfect = _nominal_agreement([["a", "a", "a"], ["b", "b", "b"]])
    no_agreement = _nominal_agreement([["a", "b", "c"], ["a", "b", "c"]])

    assert perfect["nominal_krippendorff_alpha"] == pytest.approx(1.0)
    assert no_agreement["nominal_krippendorff_alpha"] == pytest.approx(-0.25)


def test_free_marginal_kappa_uses_four_categories_including_unknown() -> None:
    assert _free_marginal_kappa_including_unknown([["a", "a", "a"]]) == pytest.approx(1.0)
    assert _free_marginal_kappa_including_unknown([["a", "b", "c"]]) == pytest.approx(
        -1.0 / 3.0
    )


def test_shared_object_or_action_tag_connects_items_for_split_screen() -> None:
    rows = [
        {"number": "1", "objects": "cup, hand", "action": "turn"},
        {"number": "2", "objects": "mug, hand", "action": "lift"},
        {"number": "3", "objects": "door", "action": "close"},
    ]

    result = _tag_overlap_summary(rows)

    assert result["items_connected_by_any_shared_object_or_action_tag"] == 2
    assert result["largest_component_items"] == 2
    assert result["is_identity_or_independence_proof"] is False
