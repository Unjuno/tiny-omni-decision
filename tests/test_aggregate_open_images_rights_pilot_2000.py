from __future__ import annotations

import pytest

from scripts.pretrained_reuse.aggregate_open_images_rights_pilot_2000 import aggregate


def _fixture():
    full = [
        {"ImageID": f"img-{i}", "AuthorProfileURL": f"profile-{i}"}
        for i in range(2000)
    ]
    first, second = full[:1000], full[1000:]
    first_results = {
        "media_downloaded": False,
        "fit_admitted": False,
        "results": [
            {
                "ImageID": f"img-{index}",
                "result": "page_shows_cc_by_2" if index < 999 else "unavailable_landing_page",
                "page_cc_license_ids": ["by/2.0"] if index < 999 else [],
            }
            for index in range(1000)
        ],
    }
    second_results = {
        "media_downloaded": False,
        "sample_input": {
            "sha256": "57ccdfd7b1f27de722dd1a7c5dec1aa465a929823a47b9257eb9354cef70582b"
        },
        "results": [
            {
                "ImageID": f"img-{index + 1000}",
                "result": "page_shows_different_cc_license"
                if index == 0
                else "no_machine_readable_cc_license_found",
                "page_cc_license_ids": ["by-nc/2.0"] if index == 0 else [],
            }
            for index in range(1000)
        ],
    }
    return (
        {
            "seed": 17,
            "sample_size": 2000,
            "records": full,
            "media_downloaded": False,
        },
        {"records": first, "media_downloaded": False},
        first_results,
        {"records": second, "media_downloaded": False},
        second_results,
    )


def test_aggregates_two_disjoint_ordered_page_audits_without_admitting_fit():
    result = aggregate(*_fixture())

    assert result["selection"]["unique_author_profiles"] == 2000
    assert result["page_results"] == {
        "no_machine_readable_cc_license_found": 999,
        "page_shows_cc_by_2": 999,
        "page_shows_different_cc_license": 1,
        "unavailable_landing_page": 1,
    }
    assert result["current_page_license_ids"] == {"by/2.0": 999, "by-nc/2.0": 1}
    assert result["fit_admitted"] is False


def test_rejects_reused_author_profiles():
    fixture = list(_fixture())
    fixture[0]["records"][3]["AuthorProfileURL"] = "profile-0"

    with pytest.raises(ValueError, match="duplicate AuthorProfileURL"):
        aggregate(*fixture)


def test_rejects_page_results_not_matching_tail_ids():
    fixture = list(_fixture())
    fixture[4]["results"][0]["ImageID"] = "unknown"

    with pytest.raises(ValueError, match="last 1000 images"):
        aggregate(*fixture)
