from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from scripts.pretrained_reuse.fit_clotho_soft_vote_train_cv import (  # noqa: E402
    assign_group_folds,
    candidate_inputs,
    normalize_candidate_features,
    validate_train_rows,
)


def _rows() -> list[dict[str, object]]:
    rows = []
    for group in range(5):
        for item in range(2):
            yes = (group + item) % 2
            rows.append(
                {
                    "source_id": f"source-{group}-{item}",
                    "question": f"question-{group}-{item}",
                    "uploader": f"Uploader {group}",
                    "votes": ["yes"] * (2 if yes else 1) + ["no"] * (1 if yes else 2),
                    "target": yes,
                }
            )
    return rows


def test_rows_keep_uploader_groups_and_fold_assignment_is_deterministic() -> None:
    rows = validate_train_rows(_rows())
    first = assign_group_folds(rows)
    second = assign_group_folds(rows)
    assert first == second
    assert len(set(first)) == 5
    assert max(first.count(fold) for fold in range(5)) - min(
        first.count(fold) for fold in range(5)
    ) <= 2
    by_uploader: dict[str, set[int]] = {}
    for row, fold in zip(rows, first, strict=True):
        by_uploader.setdefault(str(row["uploader"]), set()).add(fold)
    assert all(len(folds) == 1 for folds in by_uploader.values())


def test_rows_reject_inconsistent_majority_and_duplicate_examples() -> None:
    invalid = _rows()
    invalid[0]["target"] = 1 - int(invalid[0]["target"])
    with pytest.raises(ValueError, match="majority"):
        validate_train_rows(invalid)

    duplicate = _rows()
    duplicate[1]["source_id"] = duplicate[0]["source_id"]
    duplicate[1]["question"] = duplicate[0]["question"]
    duplicate[1]["target"] = duplicate[0]["target"]
    duplicate[1]["votes"] = duplicate[0]["votes"]
    with pytest.raises(ValueError, match="duplicate TRAIN"):
        validate_train_rows(duplicate)


def test_candidate_input_has_two_options_and_expected_feature_width() -> None:
    audio = torch.zeros(3, 384)
    question = torch.ones(3, 384)
    features = candidate_inputs(audio, question)
    assert features.shape == (3, 2, 770)
    assert torch.equal(features[:, 0, -2:], torch.tensor([[1.0, 0.0]]).expand(3, -1))
    assert torch.equal(features[:, 1, -2:], torch.tensor([[0.0, 1.0]]).expand(3, -1))


def test_normalization_preserves_categorical_option_identity() -> None:
    audio = torch.randn(6, 384)
    question = torch.randn(6, 384)
    features = candidate_inputs(audio, question)
    normalized = normalize_candidate_features(features, torch.tensor([0, 1, 2, 3]))
    assert torch.equal(normalized[..., -2:], features[..., -2:])
    assert torch.equal(normalized[:, 0, :768], normalized[:, 1, :768])
