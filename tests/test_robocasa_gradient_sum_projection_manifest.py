import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_saved_robocasa_gradient_projection_is_scoped_to_train_groups():
    path = ROOT / "manifests/pretrained_reuse/robocasa-gradient-sum-projection-20261208.json"
    result = json.loads(path.read_text(encoding="utf-8"))

    assert result["scope"]["groups"] == 68
    assert result["scope"]["optimizer_updates"] == 0
    assert result["scope"]["validation_data_loaded"] is False
    assert result["scope"]["gpu_used"] is False
    assert result["auxiliary_loss_weight"] == 1.0
    for condition in (
        result["seed17_initialization"],
        result["validation_selected_checkpoint_train_diagnostic"],
    ):
        assert condition["groups_with_nonpositive_primary_projection"] == 0
        assert condition["groups_with_nonpositive_auxiliary_projection"] == 0
