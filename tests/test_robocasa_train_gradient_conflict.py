from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.audit_robocasa_train_gradient_conflict import (  # noqa: E402
    _measure_model,
    gradient_cosine_and_norms,
)
from scripts.train_robocasa_temporal_decision_probe import TemporalDecisionNet  # noqa: E402


def test_gradient_cosine_reports_orthogonal_shared_gradients() -> None:
    result = gradient_cosine_and_norms(
        (torch.tensor([1.0, 0.0]),), (torch.tensor([0.0, 2.0]),)
    )
    assert result["cosine"] == pytest.approx(0.0)
    assert result["stage_gradient_l2"] == pytest.approx(1.0)
    assert result["auxiliary_gradient_l2"] == pytest.approx(2.0)


def test_train_group_gradient_audit_reports_shared_modules_only() -> None:
    torch.manual_seed(17)
    model = TemporalDecisionNet(
        "cross_attention_multitask", multitask=True, task_count=17
    )
    results = _measure_model(
        model,
        video=torch.randn(4, 8, 768),
        state=torch.randn(4, 8, 16),
        stage_targets=torch.tensor([0, 1, 2, 3]),
        auxiliary_targets=torch.tensor([0, 1, 0, 1]),
        groups=np.asarray(["g1", "g1", "g2", "g2"]),
    )
    assert results["group_macro_cosine"]["groups"] == 2
    assert set(results["per_module_group_macro_cosine"]) == {
        "video_projection",
        "state_projection",
        "video_to_state",
        "state_to_video",
        "fusion",
        "recurrent",
    }
    assert np.isfinite(results["group_weighted_cosine"]["cosine"])
    assert all(
        module["groups"] == 2
        for module in results["per_module_group_macro_cosine"].values()
    )
