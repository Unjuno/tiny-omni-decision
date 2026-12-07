import pytest

torch = pytest.importorskip("torch")

from scripts.pretrained_reuse.train_robocasa365_frozen_action_readouts import (  # noqa: E402
    ActionWorldReadout,
    paired_group_bootstrap_delta,
)


def test_cross_attention_auxiliary_head_backpropagates_to_both_input_streams():
    model = ActionWorldReadout("cross_attention", auxiliary_state=True)
    video = torch.randn(2, 8, 768, requires_grad=True)
    state = torch.randn(2, 8, 16, requires_grad=True)
    task = torch.tensor([0, 3])

    action, future_state, latent = model(video, state, task)
    (action.square().mean() + future_state.square().mean()).backward()

    assert action.shape == (2, 12)
    assert future_state.shape == (2, 16)
    assert latent.shape == (2, 64)
    assert video.grad is not None and torch.isfinite(video.grad).all()
    assert state.grad is not None and torch.isfinite(state.grad).all()


def test_action_only_candidate_has_no_auxiliary_prediction_head():
    model = ActionWorldReadout("concat", auxiliary_state=False)
    action, future_state, latent = model(
        torch.randn(1, 8, 768), torch.randn(1, 8, 16), torch.tensor([2])
    )

    assert action.shape == (1, 12)
    assert future_state is None
    assert latent.shape == (1, 64)


def test_paired_bootstrap_resamples_scene_groups_and_uses_lower_as_improvement():
    tasks = torch.arange(5).repeat_interleave(2).numpy()
    groups = [f"{task}:{replica}" for task in range(5) for replica in range(2)]
    target = torch.zeros(10, 12).numpy()

    result = paired_group_bootstrap_delta(
        torch.zeros_like(torch.from_numpy(target)).numpy(),
        torch.ones_like(torch.from_numpy(target)).numpy(),
        target,
        tasks,
        groups,
        repetitions=100,
        seed=17,
    )

    assert result["point_delta"] == -1.0
    assert result["percentile_95_ci"] == [-1.0, -1.0]
    assert result["resampling_unit"].startswith("unique layout:style")
