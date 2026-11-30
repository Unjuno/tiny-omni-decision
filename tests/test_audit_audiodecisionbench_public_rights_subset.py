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
