from pathlib import Path

from scripts.audit_clevrer_exposure_r2_worktrees import (
    _blocked,
    _scene_id_from_row,
)


def test_protected_worktree_paths_are_excluded():
    for component in (
        "test", "tests", "sealed", "audit", "audits", "holdout", "holdouts",
        "heldout", "eval", "evaluation", "blind", "testdata",
    ):
        assert _blocked(Path("docs") / component / "metadata.json")
    assert _blocked(Path("run") / "feature-env" / "Lib" / "site-packages" / "x.json")
    assert not _blocked(Path("docs") / "validation" / "metadata.json")


def test_extract_scene_ids_only_from_recognized_train_identity():
    assert _scene_id_from_row({"scene_group_id": "clevrer:train:scene-0037"}) == 37
    assert _scene_id_from_row({
        "source": "MIT-IBM/CLEVRER@98b842082ba4f7c18b6b9e3f39145871782a65ef",
        "split": "train",
        "scene_index": 39,
    }) == 39
    assert _scene_id_from_row({
        "source": "MIT-IBM/CLEVRER@98b842082ba4f7c18b6b9e3f39145871782a65ef",
        "split": "validation",
        "scene_index": 39,
    }) is None
