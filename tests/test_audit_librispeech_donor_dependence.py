from __future__ import annotations

from scripts.pretrained_reuse.audit_librispeech_donor_dependence import audit_donor_reuse


def test_donor_reuse_audit_counts_connected_components_and_frequencies() -> None:
    rows = [
        {
            "sample_id": "a",
            "distractor_ids_by_condition": {"exact_wordcount_hard": ["b", "x", "y"]},
        },
        {
            "sample_id": "b",
            "distractor_ids_by_condition": {"exact_wordcount_hard": ["a", "x", "z"]},
        },
        {
            "sample_id": "q",
            "distractor_ids_by_condition": {"exact_wordcount_hard": ["r", "s", "t"]},
        },
    ]

    result = audit_donor_reuse(rows)

    assert result["connected_components"] == 2
    assert result["component_size_distribution_over_components"] == {"1": 1, "2": 1}
    assert result["largest_component_rows"] == 2
    assert result["maximum_donor_reuse"] == 2
    assert result["rows_with_reused_donor"] == 2
