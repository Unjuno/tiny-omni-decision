import pytest

from scripts.pretrained_reuse.audit_robocasa_train_task_instructions import (
    _instruction_support,
    parse_task_list,
    validate_task_ids,
)


def test_parse_task_list_preserves_id_to_instruction_mapping():
    parsed = parse_task_list(
        b'{"task_index":0,"task":"Open the drawer."}\n'
        b'{"task_index":1,"task":"Close the drawer."}\n'
    )
    assert parsed == {0: "Open the drawer.", 1: "Close the drawer."}


def test_parse_task_list_rejects_duplicate_ids_and_empty_text():
    with pytest.raises(ValueError, match="duplicate task_index"):
        parse_task_list(
            b'{"task_index":0,"task":"first"}\n'
            b'{"task_index":0,"task":"second"}\n'
        )
    with pytest.raises(ValueError, match="invalid task text"):
        parse_task_list(b'{"task_index":0,"task":" "}\n')


def test_train_annotation_ids_must_resolve_to_task_text():
    validate_task_ids(
        task_indices={0},
        task_name_ids={2},
        task_description_ids={1},
        task_text_by_id={0: "Open", 1: "Close", 2: "Drawer task"},
    )
    with pytest.raises(ValueError, match="absent task text IDs"):
        validate_task_ids(
            task_indices={3},
            task_name_ids=set(),
            task_description_ids={0},
            task_text_by_id={0: "Open"},
        )


def test_train_annotation_requires_description_text():
    with pytest.raises(ValueError, match="no task_description"):
        validate_task_ids(
            task_indices={0},
            task_name_ids={0},
            task_description_ids=set(),
            task_text_by_id={0: "task"},
        )


def test_instruction_support_counts_independent_groups_not_just_frames():
    support = _instruction_support(
        episodes={0: 3},
        groups={0: {"g1", "g2"}},
        frames={0: 300},
        text_by_id={0: "Move the cup."},
    )
    assert support == [
        {"id": 0, "text": "Move the cup.", "episodes": 3, "groups": 2, "frames": 300}
    ]
