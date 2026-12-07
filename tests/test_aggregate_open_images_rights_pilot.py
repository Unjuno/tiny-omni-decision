import hashlib
import json

import pytest

from scripts.pretrained_reuse.aggregate_open_images_rights_pilot import aggregate


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sample(rows, size, *, offset=None, parent=None):
    result = {
        "seed": 17,
        "sample_size": size,
        "input": {"sha256": "pinned-metadata"},
        "records": rows,
        "media_downloaded": False,
    }
    if offset is not None:
        result["selection_offset_zero_based"] = offset
        result["parent_sample_sha256"] = parent
    return result


def _result(sample_hash, rows, result="page_shows_cc_by_2"):
    return {
        "sample_input": {"sha256": sample_hash},
        "results": [{"ImageID": row["ImageID"], "result": result} for row in rows],
        "media_downloaded": False,
    }


def _fixture(tmp_path):
    rows = [
        {"ImageID": f"image-{index}", "AuthorProfileURL": f"author-{index}"}
        for index in range(100)
    ]
    cohort = _sample(rows, 100)
    prior = _sample(rows[:20], 20)
    incremental = _sample(rows[20:], 80, offset=20, parent="pending")
    cohort_path = tmp_path / "cohort.json"
    prior_path = tmp_path / "prior.json"
    prior_results_path = tmp_path / "prior-results.json"
    incremental_path = tmp_path / "incremental.json"
    incremental_results_path = tmp_path / "incremental-results.json"
    cohort_hash = _write(cohort_path, cohort)
    prior_hash = _write(prior_path, prior)
    incremental["parent_sample_sha256"] = cohort_hash
    incremental_hash = _write(incremental_path, incremental)
    _write(prior_results_path, _result(prior_hash, rows[:20]))
    _write(
        incremental_results_path,
        _result(incremental_hash, rows[20:], "unavailable_landing_page"),
    )
    return (
        cohort_path,
        prior_path,
        prior_results_path,
        incremental_path,
        incremental_results_path,
    )


def test_aggregates_only_matching_disjoint_seed_17_rows(tmp_path):
    result = aggregate(*_fixture(tmp_path))
    assert result["selection"]["sample_size"] == 100
    assert result["selection"]["unique_uploader_groups"] == 100
    assert result["page_results"] == {
        "page_shows_cc_by_2": 20,
        "unavailable_landing_page": 80,
    }
    assert result["fit_admitted"] is False
    assert result["media_downloaded"] is False


def test_rejects_incremental_sample_that_reuses_prior_rows(tmp_path):
    paths = _fixture(tmp_path)
    incremental = json.loads(paths[3].read_text(encoding="utf-8"))
    incremental["records"][0] = json.loads(paths[1].read_text(encoding="utf-8"))["records"][0]
    _write(paths[3], incremental)
    with pytest.raises(ValueError, match="ranked positions 21-100"):
        aggregate(*paths)


def test_rejects_result_with_missing_cohort_identity(tmp_path):
    paths = _fixture(tmp_path)
    result = json.loads(paths[4].read_text(encoding="utf-8"))
    result["results"].pop()
    _write(paths[4], result)
    with pytest.raises(ValueError, match="match the full 100-row cohort"):
        aggregate(*paths)
