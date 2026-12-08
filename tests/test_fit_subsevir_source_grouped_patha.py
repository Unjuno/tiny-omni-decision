from __future__ import annotations

import pytest


def test_joint_temporal_readout_cpu_forward_and_gradient_smoke():
    torch = pytest.importorskip("torch")
    from scripts.pretrained_reuse.fit_subsevir_source_grouped_patha import TemporalDecision

    model = TemporalDecision("joint")
    inputs = torch.zeros((2, 8, 2, 768), dtype=torch.float32)

    logits = model(inputs)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()

    logits.square().mean().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
