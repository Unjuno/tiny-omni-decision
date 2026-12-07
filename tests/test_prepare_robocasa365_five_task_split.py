import pytest

from scripts.pretrained_reuse.prepare_robocasa365_five_task_split import (
    DATASET_REVISION,
    TASKS,
    build_split,
)


def _fixture():
    prior = [
        {
            "archive": f"prior-{index}.tar",
            "archive_bytes": 100 + index,
            "episode_metadata_count": 10 + index,
            "video_file_count": 30 + index,
            "scene_group_overlap": [],
        }
        for index in range(14)
    ]
    groups = {
        "ChooseRipeFruit": {"shared-a", "fresh-a", "old-a"},
        "MultistepSteaming": {"shared-a", "fresh-b", "old-a"},
        "PortionOnSize": {"shared-b", "fresh-c"},
        "SizeSorting": {"shared-b", "fresh-d"},
        "GetToastedBread": {"shared-a", "shared-b", "fresh-e"},
    }
    old = {"old-a"}
    audits = {}
    sources = {}
    receipt = {}
    for index, task in enumerate(sorted(TASKS)):
        row = {
            "task": task,
            "revision": DATASET_REVISION,
            "path": f"{task}.tar",
            "bytes": 1000 + index,
            "sha256": f"hash-{task}",
            "local_path": f"{task}.tar",
        }
        receipt[task] = row
        audit = {
            "prior_archives_scanned": prior,
            "scene_group_episode_counts": {group: 1 for group in groups[task]},
            "scene_group_overlap_with_prior": sorted(groups[task] & old),
            "video_sha256s": [f"video-{task}"],
            "internal_duplicate_video_hash_count": 0,
        }
        if task == "GetToastedBread":
            audit["source_archive_sha256"] = row["sha256"]
            toast_audit = audit
        else:
            audits[task] = audit
            sources[task] = {
                "sha256": row["sha256"],
                "bytes": row["bytes"],
                "revision": DATASET_REVISION,
            }
    four_audit = {
        "expected_revision": DATASET_REVISION,
        "task_audits": audits,
        "sources": sources,
    }
    return four_audit, toast_audit, receipt


def test_split_is_seeded_group_first_and_excludes_prior_groups():
    inputs = _fixture()
    first = build_split(*inputs)
    second = build_split(*inputs)
    assert first == second
    split = first["group_split"]
    train = set(split["train_scene_groups"])
    validation = set(split["validation_scene_groups"])
    assert train.isdisjoint(validation)
    assert train | validation == {
        "shared-a",
        "shared-b",
        "fresh-a",
        "fresh-b",
        "fresh-c",
        "fresh-d",
        "fresh-e",
    }
    assert first["fresh_unique_scene_groups"] == 7
    assert first["fresh_scene_group_memberships_in_multiple_tasks"] == 2
    assert first["exact_video_sha256_overlap_across_candidate_tasks"] == 0


def test_rejects_changed_prior_archive_inventory():
    four, toast, receipt = _fixture()
    toast["prior_archives_scanned"] = [dict(row) for row in toast["prior_archives_scanned"]]
    toast["prior_archives_scanned"][0]["archive"] = "different-prior.tar"
    with pytest.raises(ValueError, match="different prior archive inventories"):
        build_split(four, toast, receipt)


def test_rejects_cross_task_exact_video_overlap():
    four, toast, receipt = _fixture()
    toast["video_sha256s"] = four["task_audits"]["ChooseRipeFruit"]["video_sha256s"]
    with pytest.raises(ValueError, match="exact video identity overlaps"):
        build_split(four, toast, receipt)
