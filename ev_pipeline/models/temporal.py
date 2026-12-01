"""Masked temporal convolutional network for vehicle type and warning-light state."""

from __future__ import annotations

import torch
from torch import nn

from ..edge import WINDOW
from ..flash import NUM_FLASH_FEATURES
from ..labels import VEHICLE_TYPES
from .student import EMBED_DIM

FRAME_DIM = EMBED_DIM + NUM_FLASH_FEATURES


class TemporalAttention(nn.Module):
    """Additive attention pooling over time with a validity mask."""

    def __init__(self, dim: int, hidden: int = 64) -> None:
        """Create the scoring MLP."""
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``h`` (B, T, D) with ``mask`` (B, T) and return ``(context, weights)``."""
        scores = self.score(h).squeeze(-1)
        scores = scores.masked_fill(mask < 0.5, -1e4)
        weights = torch.softmax(scores, dim=1)
        return torch.bmm(weights.unsqueeze(1), h).squeeze(1), weights


class _Heads(nn.Module):
    """Multi-task output: vehicle type logits and one light-state logit."""

    def __init__(self, dim: int, num_types: int) -> None:
        """Create both heads."""
        super().__init__()
        self.type_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim, num_types))
        self.light_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim, 1))

    def forward(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(type_logits, light_logit)``."""
        return self.type_head(ctx), self.light_head(ctx).squeeze(-1)


class _Base(nn.Module):
    """Shared input normalisation and output assembly."""

    def __init__(self, in_dim: int) -> None:
        """Register normalisation buffers for the per-frame features."""
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Store feature statistics computed on the training set."""
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp_min(1e-4))

    def normalize(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Standardise features and zero frames that are missing."""
        return (x - self.feat_mean) / self.feat_std * mask.unsqueeze(-1)


class TemporalTCN(_Base):
    """Dilated residual 1D CNN with temporal attention and two heads."""

    def __init__(self, in_dim: int = FRAME_DIM, width: int = 128, dilations: tuple[int, ...] = (1, 2, 4), num_types: int = len(VEHICLE_TYPES)) -> None:
        """Build the convolutional encoder."""
        super().__init__(in_dim)
        # Extra channel: the validity mask itself, so the network knows which frames are padding.
        self.proj = nn.Conv1d(in_dim + 1, width, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 3, padding=d, dilation=d),
                nn.BatchNorm1d(width),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Conv1d(width, width, 1),
            )
            for d in dilations
        )
        # Temporal difference branch: flicker is a change between frames.
        self.diff = nn.Conv1d(in_dim, width, 2)
        self.attention = TemporalAttention(width)
        self.heads = _Heads(width, num_types)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(type_logits, light_logit, attention)`` for ``x`` (B, T, D)."""
        x = self.normalize(x, mask)
        xt = x.transpose(1, 2)
        h = self.proj(torch.cat([xt, mask.unsqueeze(1)], dim=1))
        d = self.diff(xt)
        h = h + nn.functional.pad(d, (1, 0))
        for block in self.blocks:
            h = h + block(h)
        h = h.transpose(1, 2)
        ctx, weights = self.attention(h, mask)
        type_logits, light_logit = self.heads(ctx)
        return type_logits, light_logit, weights


def build_temporal(kind: str, **kwargs) -> TemporalTCN:
    """Create the TCN architecture used by tcn_lab and training candidates."""
    if kind != "tcn":
        raise ValueError(f"unknown temporal model: {kind}")
    return TemporalTCN(**kwargs)


def from_checkpoint(ckpt: dict) -> TemporalTCN:
    """Rebuild a temporal model from a training checkpoint (kind, width, weights)."""
    kind, width = ckpt["kind"], ckpt.get("width", 128)
    model = build_temporal(kind, width=width)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
