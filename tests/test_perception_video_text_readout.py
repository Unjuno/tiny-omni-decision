import pytest
import torch

from tiny_omni_decision.perception_video_text_readout import (
    PooledVideoTextScorer,
    SequenceVideoTextScorer,
    TextOnlyScorer,
    VideoOnlyScorer,
)


@pytest.mark.parametrize(
    "model",
    [
        TextOnlyScorer(text_dim=7, hidden_dim=8),
        VideoOnlyScorer(video_dim=12, hidden_dim=8),
        PooledVideoTextScorer(video_dim=12, text_dim=7, hidden_dim=8),
        SequenceVideoTextScorer(
            video_dim=12, text_dim=7, hidden_dim=8, attention="dot", attention_heads=2
        ),
        SequenceVideoTextScorer(
            video_dim=12, text_dim=7, hidden_dim=8, attention="cross", attention_heads=2
        ),
    ],
)
def test_video_text_readouts_return_finite_option_scores_and_gradients(model):
    video = torch.randn(3, 8, 12)
    text = torch.randn(3, 3, 7)
    if isinstance(model, TextOnlyScorer):
        logits = model(text)
    elif isinstance(model, VideoOnlyScorer):
        logits = model(video)
    else:
        logits = model(video, text)
    assert logits.shape == (3, 3)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_readouts_reject_mismatched_batches_and_nonfinite_features():
    model = SequenceVideoTextScorer(video_dim=4, text_dim=3, hidden_dim=8, attention_heads=2)
    with pytest.raises(ValueError, match="batch sizes"):
        model(torch.zeros(2, 8, 4), torch.zeros(1, 3, 3))
    text = torch.zeros(2, 3, 3)
    text[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model(torch.zeros(2, 8, 4), text)


def test_cross_attention_adds_a_measured_small_trainable_component():
    dot = SequenceVideoTextScorer(video_dim=12, text_dim=7, hidden_dim=16, attention="dot")
    cross = SequenceVideoTextScorer(video_dim=12, text_dim=7, hidden_dim=16, attention="cross")
    dot_params = sum(parameter.numel() for parameter in dot.parameters())
    cross_params = sum(parameter.numel() for parameter in cross.parameters())
    assert cross_params > dot_params
    assert cross_params - dot_params == sum(
        parameter.numel() for parameter in cross.cross_attention.parameters()
    )
