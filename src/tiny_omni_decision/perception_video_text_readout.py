"""Small readouts over frozen Perception Test video and text features."""

from __future__ import annotations

import math

import torch
from torch import nn


class TextOnlyScorer(nn.Module):
    """Question/option reference with no video input."""

    def __init__(self, text_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.text_projection = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden_dim)
        )
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
        )

    def forward(self, text: torch.Tensor) -> torch.Tensor:
        if text.ndim != 3 or text.shape[1] < 2 or text.shape[2] < 1:
            raise ValueError("text must have shape [batch, options, feature]")
        if not torch.isfinite(text).all():
            raise ValueError("features must be finite")
        return self.scorer(self.text_projection(text)).squeeze(-1)


class VideoOnlyScorer(nn.Module):
    """Predict an option index from video alone as a label-position control."""

    def __init__(self, video_dim: int = 768, hidden_dim: int = 128, option_count: int = 3):
        super().__init__()
        self.video_projection = nn.Sequential(
            nn.LayerNorm(video_dim), nn.Linear(video_dim, hidden_dim), nn.Tanh()
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, option_count)
        )

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 3 or video.shape[1] < 1 or video.shape[2] < 1:
            raise ValueError("video must have shape [batch, time, feature]")
        if not torch.isfinite(video).all():
            raise ValueError("features must be finite")
        return self.classifier(self.video_projection(video.mean(dim=1)))


class PooledVideoTextScorer(nn.Module):
    """Late-fusion reference that mean-pools the frozen video sequence."""

    def __init__(self, video_dim: int = 768, text_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.video_projection = nn.Sequential(
            nn.LayerNorm(video_dim), nn.Linear(video_dim, hidden_dim)
        )
        self.text_projection = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden_dim)
        )
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, video: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        _validate_features(video, text)
        video_summary = self.video_projection(video.mean(dim=1))
        text_options = self.text_projection(text)
        video_options = video_summary[:, None, :].expand_as(text_options)
        fused = torch.cat((video_options, text_options, video_options * text_options), dim=-1)
        return self.scorer(fused).squeeze(-1)


class SequenceVideoTextScorer(nn.Module):
    """Compare dot-product and multi-head cross-attention over LSTM frame states."""

    def __init__(
        self,
        video_dim: int = 768,
        text_dim: int = 256,
        hidden_dim: int = 128,
        attention: str = "dot",
        attention_heads: int = 4,
    ) -> None:
        super().__init__()
        if attention not in {"dot", "cross"}:
            raise ValueError("attention must be 'dot' or 'cross'")
        if hidden_dim % 2:
            raise ValueError("hidden_dim must be even for the bidirectional LSTM")
        if hidden_dim % attention_heads:
            raise ValueError("hidden_dim must be divisible by attention_heads")
        self.attention = attention
        self.hidden_dim = hidden_dim
        self.video_projection = nn.Sequential(
            nn.LayerNorm(video_dim), nn.Linear(video_dim, hidden_dim)
        )
        self.temporal_encoder = nn.LSTM(
            hidden_dim, hidden_dim // 2, batch_first=True, bidirectional=True
        )
        self.text_projection = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden_dim)
        )
        self.cross_attention = (
            nn.MultiheadAttention(hidden_dim, attention_heads, batch_first=True)
            if attention == "cross"
            else None
        )
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, video: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        _validate_features(video, text)
        batch, time_steps, _ = video.shape
        option_count = text.shape[1]
        temporal, _ = self.temporal_encoder(torch.tanh(self.video_projection(video)))
        queries = self.text_projection(text).reshape(batch * option_count, 1, self.hidden_dim)
        memory = (
            temporal[:, None, :, :]
            .expand(batch, option_count, time_steps, self.hidden_dim)
            .reshape(batch * option_count, time_steps, self.hidden_dim)
        )
        if self.attention == "cross":
            attended, _ = self.cross_attention(queries, memory, memory, need_weights=False)
        else:
            weights = torch.softmax(
                (memory * queries).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_dim), dim=1
            )
            attended = (memory * weights).sum(dim=1, keepdim=True)
        fused = self.fusion_norm(queries + attended)
        combined = torch.cat((fused, queries, fused * queries), dim=-1)
        return self.scorer(combined.squeeze(1)).reshape(batch, option_count)


def _validate_features(video: torch.Tensor, text: torch.Tensor) -> None:
    if video.ndim != 3 or video.shape[1] < 1 or video.shape[2] < 1:
        raise ValueError("video must have shape [batch, time, feature]")
    if text.ndim != 3 or text.shape[1] < 2 or text.shape[2] < 1:
        raise ValueError("text must have shape [batch, options, feature]")
    if video.shape[0] != text.shape[0]:
        raise ValueError("video and text batch sizes must match")
    if not torch.isfinite(video).all() or not torch.isfinite(text).all():
        raise ValueError("features must be finite")
