import numpy as np
import pytest

from scripts.pretrained_reuse.fit_robocasa_multitask import _smoke_indices


def test_smoke_subset_covers_tasks_and_every_stage_deterministically():
    records = [
        {"split": "train", "task": "blender"},
        {"split": "train", "task": "dishwasher"},
        {"split": "train", "task": "dishwasher"},
        {"split": "train", "task": "stir"},
        {"split": "train", "task": "stir"},
        {"split": "train", "task": "navigate"},
        {"split": "validation", "task": "blender"},
        {"split": "validation", "task": "dishwasher"},
        {"split": "validation", "task": "dishwasher"},
        {"split": "validation", "task": "stir"},
        {"split": "validation", "task": "stir"},
        {"split": "validation", "task": "navigate"},
    ]
    stages = np.asarray([-1, 1, 2, 3, 4, -1, -1, 1, 2, 3, 4, -1])

    selected = _smoke_indices(records, stages, "train", limit=6, seed=17)
    repeated = _smoke_indices(records, stages, "train", limit=6, seed=17)

    assert np.array_equal(selected, repeated)
    assert {records[index]["task"] for index in selected} == {
        "blender",
        "dishwasher",
        "stir",
        "navigate",
    }
    assert {int(stages[index]) for index in selected if stages[index] >= 0} == {1, 2, 3, 4}


def test_smoke_subset_rejects_limits_that_cannot_cover_each_stage():
    records = [
        {"split": "validation", "task": "dishwasher"},
        {"split": "validation", "task": "dishwasher"},
        {"split": "validation", "task": "stir"},
        {"split": "validation", "task": "navigate"},
    ]
    with pytest.raises(ValueError, match="too small"):
        _smoke_indices(records, np.asarray([0, 1, 2, -1]), "validation", limit=2, seed=17)


def test_smoke_subset_uses_only_requested_split():
    records = [
        {"split": "train", "task": "train-task"},
        {"split": "validation", "task": "validation-task"},
    ]

    selected = _smoke_indices(records, np.asarray([-1, -1]), "validation", limit=1, seed=17)

    assert selected.tolist() == [1]
