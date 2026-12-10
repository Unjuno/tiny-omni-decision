import pytest

torch = pytest.importorskip("torch")

from tiny_omni_decision.fairplay_spatial_model import (  # noqa: E402
    FairPlaySharedLatentReadout,
    fairplay_parity_loss,
)


def _batch():
    return (
        torch.randn(4, 5, 6),
        torch.randn(4, 5, 6),
        torch.randn(4, 7, 8),
        torch.rand(4, 5, 1),
        torch.rand(4, 7, 3),
    )


def test_shared_latent_readout_shapes_and_auxiliary_losses():
    model = FairPlaySharedLatentReadout(6, 8, width=16, heads=4, latent_count=4)
    output = model(*_batch())
    losses = fairplay_parity_loss(
        output,
        torch.tensor([0, 1, 0, 1]),
        torch.tensor([0, 1, 0, 1]),
        torch.tensor([1, 0, 1, 0]),
    )
    assert output.audio_swap_logit.shape == (4,)
    assert output.video_reflection_logit.shape == (4,)
    assert output.parity_logits.shape == (4, 2)
    assert set(losses) == {"total", "parity", "audio_aux", "video_aux"}
    assert torch.isfinite(losses["total"])


@pytest.mark.parametrize("loss_name", ["parity", "audio_aux", "video_aux"])
def test_every_output_loss_reaches_shared_latent_parameters(loss_name):
    model = FairPlaySharedLatentReadout(6, 8, width=16, heads=4, latent_count=4)
    output = model(*_batch())
    losses = fairplay_parity_loss(
        output,
        torch.tensor([0, 1, 0, 1]),
        torch.tensor([0, 1, 0, 1]),
        torch.tensor([1, 0, 1, 0]),
    )
    losses[loss_name].backward()
    grad = model.latent_queries.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert torch.linalg.vector_norm(grad) > 0


def test_ordered_stereo_side_tokens_are_not_mean_collapsed():
    model = FairPlaySharedLatentReadout(6, 8, width=16, heads=4, latent_count=4)
    left, right, video, audio_pos, video_pos = _batch()
    model.eval()
    original = model(left, right, video, audio_pos, video_pos).parity_logits
    swapped = model(right, left, video, audio_pos, video_pos).parity_logits
    assert not torch.equal(original, swapped)


def test_model_rejects_nonfinite_video_positions():
    model = FairPlaySharedLatentReadout(6, 8, width=16, heads=4, latent_count=4)
    batch = list(_batch())
    batch[4][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model(*batch)
