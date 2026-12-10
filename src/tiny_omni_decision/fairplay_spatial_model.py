"""Shared-latent audio/video transform-parity readout.

This module consumes frozen, stereo-preserving audio tokens and spatial video
features. It is a narrow experiment component, not a general Omni model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FairPlayParityOutput:
    audio_swap_logit: Tensor
    video_reflection_logit: Tensor
    parity_logits: Tensor


class FairPlaySharedLatentReadout(nn.Module):
    """Predict audio transform, video transform, and their parity jointly.

    Separate feature projections preserve modality-specific inputs. A small
    latent array cross-attends to both modalities, then self-attends so every
    output head's loss can update the shared latent representation.
    """

    def __init__(
        self,
        audio_size: int,
        video_size: int,
        *,
        width: int = 64,
        heads: int = 4,
        latent_count: int = 4,
    ) -> None:
        super().__init__()
        if min(audio_size, video_size, width, heads, latent_count) < 1:
            raise ValueError("model dimensions must be positive")
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.audio_size = audio_size
        self.video_size = video_size
        self.width = width
        self.audio_projection = nn.Linear(audio_size, width)
        self.audio_position = nn.Linear(1, width, bias=False)
        self.audio_side = nn.Embedding(2, width)
        self.video_projection = nn.Linear(video_size, width)
        self.video_position = nn.Linear(3, width, bias=False)
        self.modality = nn.Embedding(2, width)
        self.latent_queries = nn.Parameter(torch.empty(1, latent_count, width))
        nn.init.normal_(self.latent_queries, std=width**-0.5)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.self_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.output_norm = nn.LayerNorm(width)
        self.audio_swap_head = nn.Linear(width, 1)
        self.video_reflection_head = nn.Linear(width, 1)
        self.parity_head = nn.Linear(width, 2)

    def forward(
        self,
        audio_left: Tensor,
        audio_right: Tensor,
        video_tokens: Tensor,
        audio_positions: Tensor,
        video_positions: Tensor,
        *,
        audio_mask: Tensor | None = None,
        video_mask: Tensor | None = None,
    ) -> FairPlayParityOutput:
        """Inputs are [B,T,D] stereo tokens and [B,V,D] positioned video tokens."""
        if audio_left.ndim != 3 or audio_right.shape != audio_left.shape:
            raise ValueError("left/right audio must share [B,T,D] shape")
        batch, audio_steps, audio_size = audio_left.shape
        if audio_size != self.audio_size or audio_steps < 1:
            raise ValueError("audio feature size/length mismatch")
        if video_tokens.ndim != 3 or video_tokens.shape[0] != batch:
            raise ValueError("video tokens must have shape [B,V,D]")
        video_steps = video_tokens.shape[1]
        if video_steps < 1 or video_tokens.shape[2] != self.video_size:
            raise ValueError("video feature size/length mismatch")
        if audio_positions.shape != (batch, audio_steps, 1):
            raise ValueError("audio positions must have shape [B,T,1]")
        if video_positions.shape != (batch, video_steps, 3):
            raise ValueError("video positions must have shape [B,V,3]")
        if audio_mask is None:
            audio_mask = torch.ones(batch, audio_steps, dtype=torch.bool, device=audio_left.device)
        if video_mask is None:
            video_mask = torch.ones(
                batch, video_steps, dtype=torch.bool, device=video_tokens.device
            )
        if audio_mask.shape != (batch, audio_steps) or video_mask.shape != (batch, video_steps):
            raise ValueError("feature masks must align with token sequences")
        if audio_mask.dtype != torch.bool or video_mask.dtype != torch.bool:
            raise ValueError("feature masks must be boolean")
        if not audio_mask.any(dim=1).all() or not video_mask.any(dim=1).all():
            raise ValueError("every example needs valid audio and video tokens")
        tensors = (audio_left, audio_right, video_tokens, audio_positions, video_positions)
        if any(not torch.isfinite(value).all() for value in tensors):
            raise ValueError("feature tensors must be finite")
        if any(value.device != self.latent_queries.device for value in tensors):
            raise ValueError("features and model must be on the same device")
        if any(value.dtype != self.latent_queries.dtype for value in tensors):
            raise ValueError("features and model must use the same dtype")

        audio_position = self.audio_position(audio_positions)
        left = (
            self.audio_projection(audio_left)
            + audio_position
            + self.audio_side.weight[0]
            + self.modality.weight[0]
        )
        right = (
            self.audio_projection(audio_right)
            + audio_position
            + self.audio_side.weight[1]
            + self.modality.weight[0]
        )
        video = (
            self.video_projection(video_tokens)
            + self.video_position(video_positions)
            + self.modality.weight[1]
        )
        memory = torch.cat((left, right, video), dim=1)
        memory_mask = torch.cat((audio_mask, audio_mask, video_mask), dim=1)
        latent = self.latent_queries.expand(batch, -1, -1)
        attended, _ = self.cross_attention(
            latent,
            memory,
            memory,
            key_padding_mask=~memory_mask,
            need_weights=False,
        )
        latent = self.cross_norm(latent + attended)
        attended_latents, _ = self.self_attention(latent, latent, latent, need_weights=False)
        latent = self.self_norm(latent + attended_latents)
        latent = self.output_norm(latent + self.feed_forward(latent))
        result = FairPlayParityOutput(
            audio_swap_logit=self.audio_swap_head(latent[:, 0]).squeeze(-1),
            video_reflection_logit=self.video_reflection_head(latent[:, 1]).squeeze(-1),
            parity_logits=self.parity_head(latent[:, 2]),
        )
        if any(
            not torch.isfinite(value).all()
            for value in (
                result.audio_swap_logit,
                result.video_reflection_logit,
                result.parity_logits,
            )
        ):
            raise FloatingPointError("nonfinite parity readout output")
        return result


def fairplay_parity_loss(
    output: FairPlayParityOutput,
    parity_targets: Tensor,
    audio_swapped: Tensor,
    video_reflected: Tensor,
    *,
    audio_aux_weight: float = 0.25,
    video_aux_weight: float = 0.25,
) -> dict[str, Tensor]:
    """Return total plus task losses; aux labels denote applied transforms only."""
    if not math.isfinite(audio_aux_weight) or audio_aux_weight < 0:
        raise ValueError("audio_aux_weight must be finite and nonnegative")
    if not math.isfinite(video_aux_weight) or video_aux_weight < 0:
        raise ValueError("video_aux_weight must be finite and nonnegative")
    batch = output.parity_logits.shape[0]
    if output.parity_logits.shape != (batch, 2):
        raise ValueError("parity logits must have shape [B,2]")
    auxiliary_logits = (output.audio_swap_logit, output.video_reflection_logit)
    if any(value.shape != (batch,) for value in auxiliary_logits):
        raise ValueError("auxiliary logits must have shape [B]")
    if any(value.shape != (batch,) for value in (parity_targets, audio_swapped, video_reflected)):
        raise ValueError("targets must have shape [B]")
    if not torch.isfinite(output.parity_logits).all() or not torch.isfinite(
        output.audio_swap_logit
    ).all() or not torch.isfinite(output.video_reflection_logit).all():
        raise ValueError("logits must be finite")
    parity = F.cross_entropy(output.parity_logits.float(), parity_targets.long())
    audio_aux = F.binary_cross_entropy_with_logits(
        output.audio_swap_logit.float(), audio_swapped.float()
    )
    video_aux = F.binary_cross_entropy_with_logits(
        output.video_reflection_logit.float(), video_reflected.float()
    )
    total = parity + audio_aux_weight * audio_aux + video_aux_weight * video_aux
    if not torch.isfinite(total):
        raise FloatingPointError("nonfinite multi-output loss")
    return {"total": total, "parity": parity, "audio_aux": audio_aux, "video_aux": video_aux}
