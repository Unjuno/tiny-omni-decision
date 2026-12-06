"""Small shared DINO/text cross-attention readout for Snapshot Decision tasks."""

from __future__ import annotations

import torch
from torch import nn


class SnapshotCrossAttentionDecision(nn.Module):
    """Score supplied answer options against frozen event spatial features."""

    TASKS = ("presence", "count")

    def __init__(self, *, input_width: int = 384, width: int = 128, heads: int = 4):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.image_projection = nn.Sequential(nn.Linear(input_width, width), nn.LayerNorm(width))
        self.text_projection = nn.Sequential(nn.Linear(input_width, width), nn.LayerNorm(width))
        self.task_embedding = nn.Embedding(len(self.TASKS), width)
        self.cross_attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.query_norm = nn.LayerNorm(width)
        self.output_heads = nn.ModuleDict(
            {
                task: nn.Sequential(
                    nn.Linear(width * 2, width),
                    nn.GELU(),
                    nn.Linear(width, 1),
                )
                for task in self.TASKS
            }
        )

    def forward(
        self,
        image_tokens: torch.Tensor,
        option_text: torch.Tensor,
        *,
        task: str,
    ) -> torch.Tensor:
        if task not in self.output_heads:
            raise ValueError(f"unsupported Decision task: {task}")
        if image_tokens.ndim != 3 or option_text.ndim != 3:
            raise ValueError("inputs must be [batch, tokens/options, width]")
        if image_tokens.shape[0] != option_text.shape[0]:
            raise ValueError("image and option batch sizes differ")
        if image_tokens.shape[-1] != 384 or option_text.shape[-1] != 384:
            raise ValueError("frozen feature width must be 384")
        if not torch.isfinite(image_tokens).all() or not torch.isfinite(option_text).all():
            raise ValueError("non-finite frozen features")

        task_index = self.TASKS.index(task)
        image = self.image_projection(image_tokens)
        query = self.text_projection(option_text) + self.task_embedding.weight[task_index]
        attended, _ = self.cross_attention(query, image, image, need_weights=False)
        fused = self.query_norm(query + attended)
        return self.output_heads[task](torch.cat((fused, query), dim=-1)).squeeze(-1)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
