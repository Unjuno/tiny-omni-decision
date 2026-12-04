import importlib

import pytest

torch = pytest.importorskip("torch")
multitask_audio = importlib.import_module("tiny_omni_decision.multitask_audio")
SharedAudioTextDecision = multitask_audio.SharedAudioTextDecision
multitask_audio_loss = multitask_audio.multitask_audio_loss


def _inputs():
    torch.manual_seed(17)
    audio = torch.randn(2, 9, 12)
    candidates = torch.randn(2, 4, 5, 10)
    audio_mask = torch.ones(2, 9, dtype=torch.bool)
    candidate_mask = torch.ones(2, 4, 5, dtype=torch.bool)
    candidate_mask[0, :, -1] = False
    return audio, candidates, audio_mask, candidate_mask


def test_shared_audio_text_model_outputs_options_and_phoneme_sequence():
    model = SharedAudioTextDecision(audio_size=12, text_size=10, width=16, heads=4)
    logits, phonemes = model(*_inputs())
    assert logits.shape == (2, 4)
    assert phonemes.shape == (9, 2, 41)
    assert torch.isfinite(logits).all()
    assert torch.allclose(phonemes.exp().sum(dim=-1), torch.ones(9, 2), atol=1e-6)


def test_choice_candidates_are_permutation_equivariant():
    model = SharedAudioTextDecision(audio_size=12, text_size=10, width=16, heads=4).eval()
    audio, candidates, audio_mask, candidate_mask = _inputs()
    order = torch.tensor([2, 0, 3, 1])
    with torch.inference_mode():
        original, _ = model(audio, candidates, audio_mask, candidate_mask)
        permuted, _ = model(
            audio, candidates[:, order], audio_mask, candidate_mask[:, order]
        )
    assert torch.allclose(permuted, original[:, order], atol=1e-6)


def test_both_losses_reach_shared_audio_latent_and_their_own_heads():
    model = SharedAudioTextDecision(audio_size=12, text_size=10, width=16, heads=4)
    audio, candidates, audio_mask, candidate_mask = _inputs()
    option_logits, phoneme_log_probs = model(audio, candidates, audio_mask, candidate_mask)
    choice = torch.nn.functional.cross_entropy(option_logits, torch.tensor([1, 3]))
    choice_grad = torch.autograd.grad(
        choice,
        (model.audio_projection.weight, model.cross_attention.in_proj_weight),
        retain_graph=True,
    )
    ctc = torch.nn.functional.ctc_loss(
        phoneme_log_probs,
        torch.tensor([1, 2, 3, 4]),
        torch.tensor([9, 9]),
        torch.tensor([2, 2]),
        blank=0,
    )
    ctc_grad = torch.autograd.grad(
        ctc,
        (model.audio_projection.weight, model.phoneme_head.weight),
    )
    assert choice_grad[0].norm() > 0
    assert choice_grad[1].norm() > 0
    assert ctc_grad[0].norm() > 0
    assert ctc_grad[1].norm() > 0


def test_multitask_loss_returns_distinct_finite_terms():
    model = SharedAudioTextDecision(audio_size=12, text_size=10, width=16, heads=4)
    option_logits, phoneme_log_probs = model(*_inputs())
    total, choice, phoneme = multitask_audio_loss(
        option_logits,
        torch.tensor([0, 3]),
        phoneme_log_probs,
        torch.tensor([1, 2, 3, 4]),
        torch.tensor([9, 9]),
        torch.tensor([2, 2]),
    )
    assert torch.isfinite(total)
    assert torch.isfinite(choice)
    assert torch.isfinite(phoneme)
    assert torch.allclose(total, choice + 0.2 * phoneme)


def test_empty_candidate_sequence_is_rejected():
    model = SharedAudioTextDecision(audio_size=12, text_size=10, width=16, heads=4)
    audio, candidates, audio_mask, candidate_mask = _inputs()
    candidate_mask[0, 0] = False
    with pytest.raises(ValueError, match="valid token"):
        model(audio, candidates, audio_mask, candidate_mask)
