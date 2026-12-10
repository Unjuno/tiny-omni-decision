import numpy as np
import pytest

from scripts.pretrained_reuse.audit_subsevir_train_target_integrity import (
    compare_lightning_labels,
)


def test_binary_frame_labels_match_spatial_mask_aggregation():
    masks = np.zeros((3, 2, 2), dtype=np.uint8)
    masks[1, 0, 0] = 1
    masks[2, 1, 1] = 1

    result = compare_lightning_labels(np.array([0, 1, 1], dtype=np.uint8), masks)

    assert result["labels_are_exactly_consistent"] is True
    assert result["derived_mask_target_mismatches"] == 0
    assert result["label_1d_class_counts"] == {"0": 1, "1": 2}


def test_binary_frame_label_audit_fails_on_disagreement_or_nonbinary_values():
    masks = np.zeros((1, 2, 2), dtype=np.uint8)
    result = compare_lightning_labels(np.array([1], dtype=np.uint8), masks)
    assert result["labels_are_exactly_consistent"] is False
    assert result["first_mismatch_rows"] == [0]

    with pytest.raises(ValueError, match="Expected binary label_1d_class"):
        compare_lightning_labels(np.array([2]), masks)
