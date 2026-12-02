from __future__ import annotations

from scripts.pretrained_reuse.audit_bsd35kcs_metadata_shortcut import (
    _tokens,
    audit_metadata_shortcut,
)


def _rows() -> list[dict[str, str]]:
    rows = []
    for label, clue in (("fx-a", "fox animal howl"), ("m-m", "orchestra violin music")):
        for index in range(10):
            rows.append(
                {
                    "sound_id": f"{label}-{index}",
                    "class": label,
                    "uploader": f"{label}-uploader-{index}",
                    "title": clue,
                    "tags": clue,
                    "description": clue,
                    "confidence": "",
                    "license": "CC0-1.0",
                }
            )
    return rows


def test_metadata_shortcut_tokens_exclude_identity_and_target_fields() -> None:
    first = _rows()[0]
    changed = dict(first, sound_id="different", uploader="different", license="restricted")

    assert _tokens(first) == _tokens(changed)


def test_metadata_shortcut_uses_deterministic_uploader_grouped_folds() -> None:
    rows = _rows()

    first = audit_metadata_shortcut(rows, seed=17)
    second = audit_metadata_shortcut(rows, seed=17)

    assert first["candidate_rows"] == 20
    assert first["fold_count"] == 5
    assert first["split_group"] == "uploader"
    assert [row["fold"] for row in first["fold_metrics"]] == list(range(5))
    assert all(
        fold["train_uploader_groups"] + fold["validation_uploader_groups"] == 20
        for fold in first["fold_metrics"]
    )
    assert first["out_of_fold_metadata_only_metrics"]["accuracy"] == 1.0
    assert (
        first["out_of_fold_metadata_only_uploader_balanced_metrics"][
            "class_uploader_macro_accuracy"
        ]
        == 1.0
    )
    assert first["out_of_fold_label_only_prior_metrics"]["accuracy"] == 0.5
    assert first["out_of_fold_label_only_prior_metrics"]["mean_confidence"] == 0.5
    assert first["out_of_fold_label_only_majority_accuracy"] == 0.5
    assert first["out_of_fold_metadata_only_metrics"] == second["out_of_fold_metadata_only_metrics"]
    assert first["audio_accessed"] is False
