from __future__ import annotations

from scripts.reconcile_clotho_aqa_exposure import CC0, CC_BY, reconcile_rows


def test_prior_fit_and_fsd_uploader_gates_remove_apparent_fresh_pool() -> None:
    train = [
        {"file_name": "seen.wav"},
        {"file_name": "fsd.wav"},
        {"file_name": "fresh.wav"},
    ]
    metadata = [
        {"file_name": "seen.wav", "license": CC0, "manufacturer": "old", "sound_link": "x/1"},
        {"file_name": "fsd.wav", "license": CC_BY, "manufacturer": "fsd-user", "sound_link": "x/2"},
        {"file_name": "fresh.wav", "license": CC0, "manufacturer": "new", "sound_link": "x/3"},
    ]
    prior = [{"file_name": "seen.wav"}]
    fsd = [{"id": "2", "uploader": "fsd-user"}]

    result = reconcile_rows(train, metadata, prior, fsd)

    assert result["counts"] == {
        "potentially_reusable_cc0_or_cc_by_assets": 3,
        "previously_admitted_and_fitted_assets": 1,
        "potential_assets_overlapping_prior_fit_pool": 1,
        "potential_assets_not_in_prior_clotho_fit_pool": 2,
        "new_vs_prior_assets_from_fsd_uploader": 1,
        "new_vs_prior_assets_with_fsd_sound_id": 1,
        "new_vs_prior_assets_with_no_detected_fsd_overlap": 1,
        "new_vs_prior_uploader_groups": 2,
    }
    assert result["decision"]["clotho_is_fresh_for_new_model_fit"] is False
    assert result["decision"]["preliminary_seed17_split_may_be_used_for_new_selection"] is False


def test_filename_html_entities_match_prior_assets() -> None:
    result = reconcile_rows(
        [{"file_name": "a&amp;b.wav"}],
        [{"file_name": "a&b.wav", "license": CC0, "manufacturer": "u", "sound_link": "x/1"}],
        [{"file_name": "a&b.wav"}],
        [],
    )

    assert result["counts"]["potential_assets_overlapping_prior_fit_pool"] == 1
    assert result["counts"]["potential_assets_not_in_prior_clotho_fit_pool"] == 0
