from argparse import Namespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from scripts.evaluate_jcommonsense_official_dev_reference import run


def test_official_dev_evaluation_refuses_to_overwrite(tmp_path):
    output = tmp_path / "existing-run"
    output.mkdir()

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run(Namespace(output=output))
