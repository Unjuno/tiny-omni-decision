import pytest

from scripts.pretrained_reuse.audit_audiodecisionbench_public_rights_subset import (
    ALLOWED_DECISION_KEYS,
    audit_public_cohort,
    classify_license_value,
)


def _decision(decision_id, group_id, license_ref, source="RealDESED"):
    return {
        "audio_asset_id": f"asset-{decision_id}",
        "coverage": {},
        "decision_id": decision_id,
        "group_id": group_id,
        "modality": "audio",
        "provenance": {
            "source_family": source,
            "task_family": "event_presence",
            "independent_evidence_id": f"recording-{group_id}",
        },
        "record_sha256": "0" * 64,
        "recorded_license_ref": license_ref,
        "source_keys": ["source-key"],
        "supervision_provenance": {},
    }


def test_license_classifier_excludes_noncommercial_and_sharealike_terms():
    assert classify_license_value("CC-BY 4.0 (Attribution License), Author: A") == "cc-by"
    assert classify_license_value("CC0 (Public Domain Dedication)") == "cc0"
    assert classify_license_value("CC-BY-NC-4.0") == "excluded_restrictive_or_sharealike"
    assert classify_license_value("CC-BY-SA-4.0") == "excluded_restrictive_or_sharealike"
    assert classify_license_value("custom public license") == "nonstandard_or_unresolved"


def test_rights_screen_keeps_whole_contrast_groups_and_outputs_aggregates_only():
    decisions = [
        _decision("1", "group-good", "by"),
        _decision("2", "group-good", "by"),
        _decision("3", "group-bad", "by"),
        _decision("4", "group-bad", "nc"),
    ]
    assets = [
        {"asset_id": "asset-1", "recorded_license_ref": "by", "parent_asset_ids": []},
        {"asset_id": "asset-2", "recorded_license_ref": "by", "parent_asset_ids": []},
        {"asset_id": "asset-3", "recorded_license_ref": "by", "parent_asset_ids": []},
        {"asset_id": "asset-4", "recorded_license_ref": "nc", "parent_asset_ids": []},
    ]
    licenses = {
        "by": {"value": "CC-BY-4.0"},
        "nc": {"value": "CC-BY-NC-4.0"},
    }

    result = audit_public_cohort(decisions, assets, licenses)

    assert result["public_decisions_total"] == 4
    assert result["contrast_groups_total"] == 2
    assert result["contrast_groups_whose_recorded_terms_all_match_allowlist"] == 1
    assert result["decisions_after_complete_contrast_group_closure"] == 2
    assert result["distinct_independent_evidence_ids_after_closure"] == 1
    assert result["decision_ids_or_asset_ids_written"] is False
    assert "group-good" not in str(result)
    assert "asset-1" not in str(result)


def test_rights_screen_fails_closed_on_unexpected_decision_trace_fields():
    decision = _decision("1", "group", "by")
    decision["target"] = "do not inspect"
    assert set(decision) != ALLOWED_DECISION_KEYS
    with pytest.raises(ValueError, match="schema changed"):
        audit_public_cohort(
            [decision],
            [{"asset_id": "asset-1", "recorded_license_ref": "by", "parent_asset_ids": []}],
            {"by": {"value": "CC-BY-4.0"}},
        )


def test_rights_screen_excludes_a_group_when_parent_license_is_unknown():
    result = audit_public_cohort(
        [_decision("1", "group", "by")],
        [{"asset_id": "asset-1", "recorded_license_ref": "by", "parent_asset_ids": ["missing"]}],
        {"by": {"value": "CC-BY-4.0"}},
    )
    assert result["contrast_groups_whose_recorded_terms_all_match_allowlist"] == 0
    assert result["contrast_groups_with_any_nonwhitelisted_or_unknown_recorded_terms"] == 1


def test_source_identity_clusters_repeated_recording_groups_without_emitting_ids():
    decisions = [
        _decision("1", "group-a", "by"),
        _decision("2", "group-b", "by"),
        _decision("3", "group-c", "by"),
    ]
    assets = [
        {
            "asset_id": "asset-1",
            "recorded_license_ref": "by",
            "parent_asset_ids": [],
            "original_recording_id": "recording-1",
            "recording_group_id": "speaker-session-1",
            "sha256": "a" * 64,
            "pcm_sha256": "1" * 64,
        },
        {
            "asset_id": "asset-2",
            "recorded_license_ref": "by",
            "parent_asset_ids": [],
            "original_recording_id": "recording-2",
            "recording_group_id": "speaker-session-1",
            "sha256": "b" * 64,
            "pcm_sha256": "2" * 64,
        },
        {
            "asset_id": "asset-3",
            "recorded_license_ref": "by",
            "parent_asset_ids": [],
            "original_recording_id": "recording-3",
            "recording_group_id": "speaker-session-3",
            "sha256": "c" * 64,
            "pcm_sha256": "3" * 64,
        },
    ]

    result = audit_public_cohort(
        decisions,
        assets,
        {"by": {"value": "CC-BY-4.0"}},
    )

    identity_audit = result["source_identity_after_contrast_group_closure"]
    candidate = identity_audit["recorded_term_allowlist_candidate"]
    assert candidate["source_connected_components_after_identity_closure"] == 2
    assert candidate["largest_source_connected_component_groups"] == 2
    assert (
        candidate["identity_overlap_counts"]["recording_group_id"][
            "identity_values_shared_across_groups"
        ]
        == 1
    )
    assert candidate["groups_touched_by_cross_group_identity"]["recording_group_id"] == 2
    assert candidate["independent_component_id_mapping_verified"] is False
    assert "asset-1" not in str(result)
    assert "speaker-session-1" not in str(result)
