"""Small shared-latent audio/text Decision model with an auxiliary phoneme task.

This is an experiment component, not a claim of general multimodal cognition.
Frozen encoders supply temporal audio and token-level candidate text features;
the trainable shared latent is supervised by both option choice and phoneme CTC.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class SharedAudioTextDecision(nn.Module):
    """Cross-attend each candidate to audio while predicting phonemes from audio."""

    def __init__(
        self,
        audio_size: int,
        text_size: int,
        width: int = 128,
        heads: int = 4,
        phoneme_classes: int = 41,
    ) -> None:
        super().__init__()
        if min(audio_size, text_size, width, heads, phoneme_classes) < 1:
            raise ValueError("model dimensions must be positive")
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.audio_projection = nn.Linear(audio_size, width)
        self.audio_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.candidate_projection = nn.Linear(text_size, width)
        self.candidate_norm = nn.LayerNorm(width)
        self.scorer = nn.Sequential(
            nn.Linear(width * 3, width), nn.GELU(), nn.Linear(width, 1)
        )
        self.phoneme_head = nn.Linear(width, phoneme_classes)

    def forward(
        self,
        audio_tokens: Tensor,
        candidate_tokens: Tensor,
        audio_mask: Tensor,
        candidate_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return option logits [B,K] and phoneme log-probabilities [T,B,V]."""
        if audio_tokens.ndim != 3 or candidate_tokens.ndim != 4:
            raise ValueError("audio/text tokens must have shapes [B,T,D] and [B,K,L,D]")
        batch, steps, _ = audio_tokens.shape
        batch2, options, text_steps, _ = candidate_tokens.shape
        if batch != batch2 or audio_mask.shape != (batch, steps):
            raise ValueError("audio feature/mask shapes do not align")
        if candidate_mask.shape != (batch, options, text_steps):
            raise ValueError("candidate feature/mask shapes do not align")
        if not audio_mask.bool().any(dim=1).all() or not candidate_mask.bool().any(dim=2).all():
            raise ValueError("each audio and candidate sequence must contain a valid token")

        shared_audio = self.audio_norm(self.audio_projection(audio_tokens))
        repeated_audio = shared_audio[:, None].expand(-1, options, -1, -1)
        repeated_mask = audio_mask[:, None].expand(-1, options, -1).reshape(
            batch * options, steps
        )
        candidate = self.candidate_projection(candidate_tokens).reshape(
            batch * options, text_steps, -1
        )
        option_mask = candidate_mask.reshape(batch * options, text_steps).bool()
        attended, _ = self.cross_attention(
            query=candidate,
            key=repeated_audio.reshape(batch * options, steps, -1),
            value=repeated_audio.reshape(batch * options, steps, -1),
            key_padding_mask=~repeated_mask.bool(),
            need_weights=False,
        )
        fused = self.candidate_norm(candidate + attended)
        mask = option_mask.unsqueeze(-1).to(fused.dtype)
        option_state = (fused * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        audio_state = (shared_audio * audio_mask.unsqueeze(-1)).sum(dim=1) / audio_mask.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        audio_state = audio_state[:, None].expand(-1, options, -1).reshape(
            batch * options, -1
        )
        pair = torch.cat([option_state, audio_state, option_state * audio_state], dim=-1)
        option_logits = self.scorer(pair).reshape(batch, options)
        phoneme_log_probs = self.phoneme_head(shared_audio).log_softmax(dim=-1).transpose(0, 1)
        if not torch.isfinite(option_logits).all() or not torch.isfinite(phoneme_log_probs).all():
            raise FloatingPointError("non-finite multi-task model output")
        return option_logits, phoneme_log_probs


def multitask_audio_loss(
    option_logits: Tensor,
    targets: Tensor,
    phoneme_log_probs: Tensor,
    phoneme_targets: Tensor,
    audio_lengths: Tensor,
    phoneme_lengths: Tensor,
    *,
    phoneme_weight: float = 0.2,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute option CE plus phoneme CTC, returning total and both terms."""
    if phoneme_weight < 0:
        raise ValueError("phoneme_weight must be nonnegative")
    choice_loss = nn.functional.cross_entropy(option_logits.float(), targets)
    phoneme_loss = nn.functional.ctc_loss(
        phoneme_log_probs.float(),
        phoneme_targets.long(),
        audio_lengths.long(),
        phoneme_lengths.long(),
        blank=0,
        reduction="mean",
        zero_infinity=False,
    )
    total = choice_loss + phoneme_weight * phoneme_loss
    if not torch.isfinite(total):
        raise FloatingPointError("non-finite multi-task loss")
    return total, choice_loss, phoneme_loss
