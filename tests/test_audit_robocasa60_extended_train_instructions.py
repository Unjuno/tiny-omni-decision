import pytest


def test_parquet_instruction_ids_are_unique_and_integer_valued(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    from scripts.pretrained_reuse.audit_robocasa60_extended_train_instructions import (
        _parquet_instruction_ids,
    )

    parquet_path = tmp_path / "episode.parquet"
    table = pyarrow.table(
        {
            "task_index": [0, 0, 0],
            "annotation.human.task_name": [1, 1, 1],
            "annotation.human.task_description": [3, 3, 3],
        }
    )
    parquet.write_table(table, parquet_path)

    assert _parquet_instruction_ids(parquet_path) == {
        "task_index": {0},
        "task_name": {1},
        "task_description": {3},
    }
