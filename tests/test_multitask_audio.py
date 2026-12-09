from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

_multitask_audio = pytest.importorskip("tiny_omni_decision.multitask_audio")
SharedAudioTextDecision = _multitask_audio.SharedAudioTextDecision
multitask_audio_loss = _multitask_audio.multitask_audio_loss


def test_shared_audio_text_decision_emits_option_and_phone_logits() -> None:
    model = SharedAudioTextDecision(8, 6, width=8, heads=2, phoneme_classes=5)
    audio = torch.randn(2, 4, 8)
    candidates = torch.randn(2, 3, 5, 6)
    audio_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    candidate_mask = torch.ones(2, 3, 5, dtype=torch.bool)

    option_logits, phoneme_log_probs = model(audio, candidates, audio_mask, candidate_mask)

    assert option_logits.shape == (2, 3)
    assert phoneme_log_probs.shape == (4, 2, 5)
    assert torch.isfinite(option_logits).all()
    assert torch.isfinite(phoneme_log_probs).all()


def test_multitask_loss_backpropagates_to_choice_and_phoneme_heads() -> None:
    model = SharedAudioTextDecision(8, 6, width=8, heads=2, phoneme_classes=5)
    audio = torch.randn(2, 5, 8)
    candidates = torch.randn(2, 3, 4, 6)
    audio_mask = torch.ones(2, 5, dtype=torch.bool)
    candidate_mask = torch.ones(2, 3, 4, dtype=torch.bool)
    logits, phone_log_probs = model(audio, candidates, audio_mask, candidate_mask)
    total, choice, phone = multitask_audio_loss(
        logits,
        torch.tensor([0, 2]),
        phone_log_probs,
        torch.tensor([1, 2, 2, 3]),
        torch.tensor([5, 5]),
        torch.tensor([2, 2]),
        phoneme_weight=0.1,
    )

    total.backward()

    assert total.item() == pytest.approx(choice.item() + 0.1 * phone.item())
    assert model.scorer[-1].weight.grad is not None
    assert model.phoneme_head.weight.grad is not None
    assert model.audio_projection.weight.grad is not None


def test_multitask_loss_rejects_negative_auxiliary_weight() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        multitask_audio_loss(
            torch.zeros(1, 2),
            torch.zeros(1, dtype=torch.long),
            torch.log_softmax(torch.zeros(2, 1, 3), dim=-1),
            torch.tensor([1]),
            torch.tensor([2]),
            torch.tensor([1]),
            phoneme_weight=-0.1,
        )
