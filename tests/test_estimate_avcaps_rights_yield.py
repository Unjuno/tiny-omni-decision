import pytest

from scripts.pretrained_reuse.estimate_avcaps_rights_yield import (
    estimate,
    hypergeometric_cdf,
    one_sided_upper_count,
)


def test_hypergeometric_cdf_matches_small_population_exactly() -> None:
    assert hypergeometric_cdf(10, 4, 3, 1) == 0.6666666666666666


def test_upper_count_is_monotone_in_observed_successes() -> None:
    assert one_sided_upper_count(1661, 20, 4) == 664
    assert one_sided_upper_count(1661, 20, 6) == 841
    assert one_sided_upper_count(1661, 20, 11) == 1229


def test_avcaps_estimate_keeps_unresolved_as_sensitivity_only() -> None:
    licenses = (
        ["by"] * 4
        + ["by_sa"] * 2
        + ["by_nd"] * 3
        + ["by_nc"] * 2
        + ["by_nc_nd"]
        + ["by_nc_sa"]
        + [None] * 7
    )
    urls = {
        "by": "https://creativecommons.org/licenses/by/2.0",
        "by_sa": "https://creativecommons.org/licenses/by-sa/2.0",
        "by_nd": "https://creativecommons.org/licenses/by-nd/2.0",
        "by_nc": "https://creativecommons.org/licenses/by-nc/2.0",
        "by_nc_nd": "https://creativecommons.org/licenses/by-nc-nd/2.0",
        "by_nc_sa": "https://creativecommons.org/licenses/by-nc-sa/2.0",
    }
    manifest = {
        "source": {"train_numeric_ids": 1661},
        "method": {"sample_n": 20},
        "sample": [
            {
                "id": str(index),
                "canonical_id_match": license_key is not None,
                "license": urls.get(license_key),
            }
            for index, license_key in enumerate(licenses)
        ],
        "results": {
            "licenses": {
                "cc_by_2_0": 4,
                "cc_by_sa_2_0": 2,
                "cc_by_nd_2_0": 3,
                "cc_by_nc_2_0": 2,
                "cc_by_nc_nd_2_0": 1,
                "cc_by_nc_sa_2_0": 1,
                "unresolved": 7,
            }
        },
    }
    result = estimate(manifest)
    assert result["results"]["allowlisted_cc_by_only"]["one_sided_upper_95_population_count"] == 664
    assert (
        result["results"]["all_unresolved_assumed_allowlisted"]["one_sided_upper_95_population_count"]
        == 1229
    )
    assert "not a design-based interval" in result["assumption"]


def test_estimate_rejects_aggregate_counts_that_do_not_match_rows() -> None:
    manifest = {
        "source": {"train_numeric_ids": 1},
        "method": {"sample_n": 1},
        "sample": [{"id": "1", "canonical_id_match": True, "license": None}],
        "results": {"licenses": {"cc_by_2_0": 1}},
    }
    with pytest.raises(ValueError, match="do not match"):
        estimate(manifest)
