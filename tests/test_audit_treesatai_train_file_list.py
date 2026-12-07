import json

import pytest

from scripts.pretrained_reuse.audit_treesatai_train_file_list import (
    audit,
    audit_lines,
    parse_filename,
)


def test_parse_filename_preserves_multispecies_labels_and_source():
    parsed = parse_filename("Pseudotsuga_menziesii_6_154201_BI_NLF.tif")
    assert parsed == {
        "label": "Pseudotsuga_menziesii",
        "genus_token": "Pseudotsuga",
        "age_class": "6",
        "sample_id": "154201",
        "source": "BI",
    }


def test_audit_lines_counts_by_source_and_does_not_claim_spatial_independence():
    result = audit_lines(
        [
            "Pinus_sylvestris_4_100_BI_NLF.tif",
            "Fagus_sylvatica_3_200_WEFL_NLF.tif",
            "Cleared_0_300_WEFL_NLF.tif",
        ]
    )
    train = result["train_list"]
    assert train["records"] == 3
    assert train["source_counts"] == {"BI": 1, "WEFL": 2}
    assert train["source_by_genus_token_counts"] == {
        "BI|Pinus": 1,
        "WEFL|Cleared": 1,
        "WEFL|Fagus": 1,
    }
    assert train["independent_spatial_or_stand_groups"] == "UNKNOWN_NOT_PRESENT_IN_FILENAME_LIST"
    assert result["interpretation"]["admitted_for_model_fit"] is False


def test_audit_lines_rejects_duplicates_and_unrecognized_names():
    with pytest.raises(ValueError, match="duplicate filenames"):
        audit_lines(["Pinus_sylvestris_4_100_BI_NLF.tif"] * 2)
    with pytest.raises(ValueError, match="outside the pinned pattern"):
        audit_lines(["not-a-treesatai-row.tif"])


def test_audit_enforces_pinned_file_hashes(tmp_path):
    path = tmp_path / "train_filenames.lst"
    path.write_text("Pinus_sylvestris_4_100_BI_NLF.tif\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the pinned"):
        audit(path)
    result = audit(path, require_pinned_hashes=False)
    serialized = json.loads(json.dumps(result))
    assert serialized["scope"]["publisher_test_or_validation_list_opened"] is False
