"""Small temporal cross-modal readout with task-specific output branches."""

from __future__ import annotations

import torch
from torch import nn


class OutputBranch(nn.Module):
    def __init__(self, width: int, output_width: int, heads: int, dropout: float):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.query, mean=0.0, std=0.02)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, output_width),
        )

    def forward(self, shared_tokens: torch.Tensor) -> torch.Tensor:
        query = self.query.expand(shared_tokens.shape[0], -1, -1)
        attended, _ = self.attention(query, shared_tokens, shared_tokens, need_weights=False)
        return self.head(self.norm(query + attended).squeeze(1))


class RoboCasaMultiTaskReadout(nn.Module):
    """Frozen-feature temporal encoders and either late or cross-attention fusion."""

    def __init__(
        self,
        *,
        stage_classes: int,
        fusion: str,
        width: int = 128,
        attention_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if fusion not in {"late", "cross_attention"}:
            raise ValueError("fusion must be 'late' or 'cross_attention'")
        if stage_classes < 2:
            raise ValueError("stage_classes must be at least two")
        self.fusion = fusion
        self.video_project = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width), nn.GELU())
        self.state_project = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, width), nn.GELU())
        self.text_project = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, width), nn.GELU())
        self.video_temporal = nn.GRU(width, width, batch_first=True)
        self.state_temporal = nn.GRU(width, width, batch_first=True)
        self.shared_queries = nn.Parameter(torch.empty(1, 4, width))
        nn.init.normal_(self.shared_queries, mean=0.0, std=0.02)

        if fusion == "cross_attention":
            self.integration = nn.MultiheadAttention(width, attention_heads, batch_first=True)
            self.integration_norm = nn.LayerNorm(width)
            self.integration_ffn = nn.Sequential(
                nn.Linear(width, width * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width * 2, width),
            )
            self.integration_ffn_norm = nn.LayerNorm(width)
        else:
            self.integration = None
            self.integration_norm = None
            self.integration_ffn = None
            self.integration_ffn_norm = None
            self.late_fusion = nn.Sequential(
                nn.Linear(width * 3, width), nn.GELU(), nn.LayerNorm(width)
            )

        self.action_branch = OutputBranch(width, 12, attention_heads, dropout)
        self.future_state_branch = OutputBranch(width, 16, attention_heads, dropout)
        self.stage_branch = OutputBranch(width, stage_classes, attention_heads, dropout)
        self.future_video_branch = OutputBranch(width, 768, attention_heads, dropout)

    def shared_parameters(self):
        """Parameters shared by all objective heads, for gradient-conflict checks."""
        excluded = ("action_branch", "future_state_branch", "stage_branch", "future_video_branch")
        return [
            parameter
            for name, parameter in self.named_parameters()
            if parameter.requires_grad and not name.startswith(excluded)
        ]

    def forward(
        self,
        video_sequence: torch.Tensor,
        state_sequence: torch.Tensor,
        text_embedding: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if video_sequence.ndim != 3 or video_sequence.shape[1:] != (4, 768):
            raise ValueError("video_sequence must have shape [batch,4,768]")
        if state_sequence.ndim != 3 or state_sequence.shape[1:] != (4, 16):
            raise ValueError("state_sequence must have shape [batch,4,16]")
        if text_embedding.ndim != 2 or text_embedding.shape[1] != 384:
            raise ValueError("text_embedding must have shape [batch,384]")
        if not (len(video_sequence) == len(state_sequence) == len(text_embedding)):
            raise ValueError("input batch sizes differ")

        video_tokens, _ = self.video_temporal(self.video_project(video_sequence))
        state_tokens, _ = self.state_temporal(self.state_project(state_sequence))
        text_token = self.text_project(text_embedding).unsqueeze(1)
        queries = self.shared_queries.expand(video_sequence.shape[0], -1, -1)

        if self.fusion == "cross_attention":
            modality_tokens = torch.cat((video_tokens, state_tokens, text_token), dim=1)
            attended, _ = self.integration(
                queries, modality_tokens, modality_tokens, need_weights=False
            )
            shared_tokens = self.integration_norm(queries + attended)
            shared_tokens = self.integration_ffn_norm(
                shared_tokens + self.integration_ffn(shared_tokens)
            )
        else:
            late_vector = self.late_fusion(
                torch.cat(
                    (video_tokens.mean(dim=1), state_tokens.mean(dim=1), text_token.squeeze(1)),
                    dim=-1,
                )
            )
            shared_tokens = queries + late_vector.unsqueeze(1)

        return {
            "action": self.action_branch(shared_tokens),
            "future_state": self.future_state_branch(shared_tokens),
            "stage_logits": self.stage_branch(shared_tokens),
            "future_video": self.future_video_branch(shared_tokens),
        }
