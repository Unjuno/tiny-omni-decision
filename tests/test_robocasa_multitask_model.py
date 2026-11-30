import pytest


def _dependencies():
    torch = pytest.importorskip("torch")
    from scripts.pretrained_reuse.robocasa_multitask_model import RoboCasaMultiTaskReadout

    return torch, RoboCasaMultiTaskReadout


@pytest.mark.parametrize("fusion", ["late", "cross_attention"])
def test_readout_emits_three_finite_task_outputs_and_shared_gradients(fusion):
    torch, RoboCasaMultiTaskReadout = _dependencies()
    torch.manual_seed(17)
    model = RoboCasaMultiTaskReadout(stage_classes=4, fusion=fusion)
    video = torch.randn(3, 4, 768)
    state = torch.randn(3, 4, 16)
    text = torch.randn(3, 384)

    output = model(video, state, text)
    loss = (
        output["action"].square().mean()
        + output["future_state"].square().mean()
        + output["stage_logits"].square().mean()
        + output["future_video"].square().mean()
    )
    loss.backward()

    assert output["action"].shape == (3, 12)
    assert output["future_state"].shape == (3, 16)
    assert output["stage_logits"].shape == (3, 4)
    assert output["future_video"].shape == (3, 768)
    assert all(torch.isfinite(value).all() for value in output.values())
    assert all(parameter.grad is not None for parameter in model.shared_parameters())
    assert all(parameter.grad is not None for parameter in model.future_video_branch.parameters())
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_readout_rejects_wrong_temporal_feature_shapes():
    torch, RoboCasaMultiTaskReadout = _dependencies()
    model = RoboCasaMultiTaskReadout(stage_classes=4, fusion="cross_attention")
    with pytest.raises(ValueError, match="video_sequence"):
        model(torch.randn(2, 3, 768), torch.randn(2, 4, 16), torch.randn(2, 384))


def test_readout_rejects_unknown_fusion_and_single_class_stage_head():
    _, RoboCasaMultiTaskReadout = _dependencies()
    with pytest.raises(ValueError, match="fusion"):
        RoboCasaMultiTaskReadout(stage_classes=4, fusion="global_linear")
    with pytest.raises(ValueError, match="stage_classes"):
        RoboCasaMultiTaskReadout(stage_classes=1, fusion="late")
