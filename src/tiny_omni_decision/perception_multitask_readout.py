"""Shared temporal latent with separate video-decision and action heads."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class MultiTaskOutputs(NamedTuple):
    decision_logits: torch.Tensor
    action_logits: torch.Tensor
    next_feature_prediction: torch.Tensor


class SharedTemporalActionDecisionScorer(nn.Module):
    """Cross-attend text options to a causal video state sequence.

    The action branch is an auxiliary objective over annotated sampled frames.
    It does not emit action probabilities as part of the Decision API.
    """

    def __init__(
        self,
        *,
        video_dim: int = 768,
        text_dim: int = 256,
        hidden_dim: int = 128,
        action_classes: int = 60,
        attention_heads: int = 4,
    ) -> None:
        super().__init__()
        if hidden_dim % attention_heads:
            raise ValueError("hidden_dim must be divisible by attention_heads")
        if action_classes < 1:
            raise ValueError("action_classes must be positive")
        self.video_projection = nn.Sequential(
            nn.LayerNorm(video_dim), nn.Linear(video_dim, hidden_dim), nn.Tanh()
        )
        self.temporal_encoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.text_projection = nn.Sequential(
            nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden_dim)
        )
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, attention_heads, batch_first=True
        )
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.decision_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.action_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, action_classes)
        )
        self.next_feature_head = nn.Linear(hidden_dim, video_dim)

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        _validate_video(video)
        temporal, _ = self.temporal_encoder(torch.tanh(self.video_projection(video)))
        return temporal

    def forward(self, video: torch.Tensor, text: torch.Tensor) -> MultiTaskOutputs:
        temporal = self.encode_video(video)
        return MultiTaskOutputs(
            self._decision_from_temporal(temporal, text),
            self.action_head(temporal),
            self.next_feature_head(temporal[:, :-1]),
        )

    def score_decision(self, video: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        return self._decision_from_temporal(self.encode_video(video), text)

    def predict_actions(self, video: torch.Tensor) -> torch.Tensor:
        return self.action_head(self.encode_video(video))

    def predict_next_features(self, video: torch.Tensor) -> torch.Tensor:
        temporal = self.encode_video(video)
        return self.next_feature_head(temporal[:, :-1])

    def _decision_from_temporal(
        self, temporal: torch.Tensor, text: torch.Tensor
    ) -> torch.Tensor:
        _validate_text(text)
        if temporal.shape[0] != text.shape[0]:
            raise ValueError("video and text batch sizes must match")
        batch, time_steps, hidden_dim = temporal.shape
        option_count = text.shape[1]
        queries = self.text_projection(text).reshape(batch * option_count, 1, hidden_dim)
        memory = (
            temporal[:, None, :, :]
            .expand(batch, option_count, time_steps, hidden_dim)
            .reshape(batch * option_count, time_steps, hidden_dim)
        )
        attended, _ = self.cross_attention(queries, memory, memory, need_weights=False)
        fused = self.fusion_norm(queries + attended)
        combined = torch.cat((fused, queries, fused * queries), dim=-1)
        decision_logits = self.decision_scorer(combined.squeeze(1)).reshape(
            batch, option_count
        )
        return decision_logits


def masked_action_cross_entropy(
    action_logits: torch.Tensor,
    targets: torch.Tensor,
    supervision_mask: torch.Tensor,
) -> torch.Tensor:
    """Classify only sampled frames covered by at least one source annotation.

    ``targets`` is multi-hot because annotated intervals may overlap. Uncovered
    frames are ignored rather than interpreted as evidence of a negative event.
    At covered frames, simultaneous labels form a uniform soft target.
    """

    if action_logits.ndim != 3:
        raise ValueError("action logits must have shape [batch, time, classes]")
    if targets.shape != action_logits.shape:
        raise ValueError("action targets must match action-logit shape")
    if supervision_mask.shape != action_logits.shape[:2]:
        raise ValueError("supervision mask must have shape [batch, time]")
    if not torch.isfinite(action_logits).all() or not torch.isfinite(targets).all():
        raise ValueError("action logits and targets must be finite")
    if torch.any(targets < 0):
        raise ValueError("action targets cannot be negative")
    mask = supervision_mask.to(dtype=torch.bool, device=action_logits.device)
    target_values = targets.to(dtype=action_logits.dtype, device=action_logits.device)
    positive_counts = target_values.sum(dim=-1)
    if torch.any(mask & (positive_counts <= 0)):
        raise ValueError("every supervised frame needs at least one action label")
    if torch.any((~mask) & (positive_counts > 0)):
        raise ValueError("labeled frames cannot be marked unsupervised")
    if not mask.any():
        return action_logits.sum() * 0.0
    distribution = target_values[mask] / positive_counts[mask].unsqueeze(-1)
    return -(distribution * F.log_softmax(action_logits[mask], dim=-1)).sum(dim=-1).mean()


def next_feature_cosine_loss(
    prediction: torch.Tensor,
    video_features: torch.Tensor,
) -> torch.Tensor:
    """Predict each next frozen frame feature from its causal shared state."""

    if video_features.ndim != 3 or video_features.shape[1] < 2:
        raise ValueError("video targets must have shape [batch, at least 2 frames, features]")
    if prediction.shape != video_features[:, 1:].shape:
        raise ValueError("next-feature predictions must align with following frames")
    if not torch.isfinite(prediction).all() or not torch.isfinite(video_features).all():
        raise ValueError("next-feature inputs must be finite")
    predicted_unit = F.normalize(prediction, dim=-1, eps=1e-8)
    target_unit = F.normalize(video_features[:, 1:].detach(), dim=-1, eps=1e-8)
    return (1.0 - (predicted_unit * target_unit).sum(dim=-1)).mean()


def shared_gradient_cosine(
    decision_loss: torch.Tensor,
    action_loss: torch.Tensor,
    shared_parameters: tuple[nn.Parameter, ...],
) -> torch.Tensor:
    """Return cosine between task gradients without changing accumulated grads."""

    if not shared_parameters:
        raise ValueError("at least one shared parameter is required")
    decision_grads = torch.autograd.grad(
        decision_loss, shared_parameters, retain_graph=True, allow_unused=True
    )
    action_grads = torch.autograd.grad(
        action_loss, shared_parameters, retain_graph=True, allow_unused=True
    )
    decision_parts = [gradient.reshape(-1) for gradient in decision_grads if gradient is not None]
    action_parts = [gradient.reshape(-1) for gradient in action_grads if gradient is not None]
    if not decision_parts or not action_parts:
        raise ValueError("both tasks must reach at least one shared parameter")
    decision_flat = torch.cat(decision_parts)
    action_flat = torch.cat(action_parts)
    denominator = decision_flat.norm() * action_flat.norm()
    if denominator <= torch.finfo(decision_flat.dtype).eps:
        raise ValueError("cannot measure gradient cosine for a zero task gradient")
    return torch.dot(decision_flat, action_flat) / denominator


def build_action_frame_targets(
    *,
    frame_count: int,
    annotations: list[dict[str, object]],
    action_class_to_index: dict[int, int],
    requested_frames: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Align inclusive source action intervals to the frozen uniform frame sample."""

    if frame_count < 1 or requested_frames < 1:
        raise ValueError("frame_count and requested_frames must be positive")
    indices = (
        [0]
        if requested_frames == 1
        else [
            round(index * (frame_count - 1) / (requested_frames - 1))
            for index in range(requested_frames)
        ]
    )
    if not action_class_to_index or sorted(action_class_to_index.values()) != list(
        range(len(action_class_to_index))
    ):
        raise ValueError("action class indices must be contiguous from zero")
    targets = torch.zeros(len(indices), len(action_class_to_index), dtype=torch.float32)
    mask = torch.zeros(len(indices), dtype=torch.bool)
    stats = {
        "segments_total": len(annotations),
        "segments_invalid": 0,
        "segments_unmapped": 0,
        "segments_hit_by_sample": 0,
        "sampled_frames_with_labels": 0,
    }
    for annotation in annotations:
        frame_ids = annotation.get("frame_ids")
        label_id = annotation.get("label_id")
        valid = (
            isinstance(frame_ids, list)
            and len(frame_ids) == 2
            and all(type(value) is int for value in frame_ids)
            and type(label_id) is int
            and 0 <= frame_ids[0] <= frame_ids[1] < frame_count
        )
        if not valid:
            stats["segments_invalid"] += 1
            continue
        if label_id not in action_class_to_index:
            stats["segments_unmapped"] += 1
            continue
        label_index = action_class_to_index[label_id]
        sampled_positions = [
            position
            for position, frame_index in enumerate(indices)
            if frame_ids[0] <= frame_index <= frame_ids[1]
        ]
        if not sampled_positions:
            continue
        stats["segments_hit_by_sample"] += 1
        for position in sampled_positions:
            targets[position, label_index] = 1.0
            mask[position] = True
    stats["sampled_frames_with_labels"] = int(mask.sum().item())
    return targets, mask, stats


def _validate_video(video: torch.Tensor) -> None:
    if video.ndim != 3 or video.shape[1] < 2 or video.shape[2] < 1:
        raise ValueError("video must have shape [batch, at least 2 frames, features]")
    if not torch.isfinite(video).all():
        raise ValueError("video features must be finite")


def _validate_text(text: torch.Tensor) -> None:
    if text.ndim != 3 or text.shape[1] < 2 or text.shape[2] < 1:
        raise ValueError("text must have shape [batch, at least 2 options, features]")
    if not torch.isfinite(text).all():
        raise ValueError("text features must be finite")
