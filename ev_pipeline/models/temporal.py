"""Temporal decision models over a fixed-length window of one track.

Every frame contributes the visual embedding (path A) concatenated with the
photometric flash features (path B). Three encoders are provided:

* :class:`TemporalTCN` - single-stream dilated 1D CNN (legacy checkpoint compatible);
* :class:`TemporalTwoStreamTCN` (``tcn2``) - disentangled architecture where the
  vehicle-type head reads the visual embedding while the light-state head sees
  only dynamic / photometric signals (eliminating the static appearance shortcut
  behind high frozen-window FPR);
  ``tcn2d`` is the same model whose light stream sees only temporal changes
  (no absolute photometric level), so a static window carries no light evidence;
* :class:`TemporalGRU` - bidirectional GRU baseline.

All models support post-hoc temperature scaling baked into the forward logits
so OpenVINO exports preserve calibrated probabilities at zero runtime cost.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..edge import WINDOW
from ..flash import NUM_FLASH_FEATURES
from ..flicker import GRID_DIM, band_energy_basis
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
    """Shared input normalisation and temperature scaling."""

    def __init__(self, in_dim: int, grid_dim: int = 0) -> None:
        """Register normalisation and calibration buffers.

        ``grid_dim`` is the number of trailing flicker-grid features
        (current + previous frame, see :mod:`ev_pipeline.flicker`), 0 if absent.
        """
        super().__init__()
        self.in_dim = in_dim
        self.grid_dim = int(grid_dim)
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.register_buffer("temp_type", torch.ones(1), persistent=False)
        self.register_buffer("temp_light", torch.ones(1), persistent=False)

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Store feature statistics computed on the training set."""
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp_min(1e-4))

    def set_temperature(self, temp_type: float = 1.0, temp_light: float = 1.0) -> None:
        """Set post-hoc logit calibration temperatures."""
        self.temp_type.fill_(max(float(temp_type), 0.05))
        self.temp_light.fill_(max(float(temp_light), 0.05))

    def scale_logits(self, type_logits: torch.Tensor, light_logit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply calibration temperatures to both output heads."""
        return type_logits / self.temp_type, light_logit / self.temp_light

    def normalize(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Standardise features and zero frames that are missing."""
        return (x - self.feat_mean) / self.feat_std * mask.unsqueeze(-1)


class TemporalTCN(_Base):
    """Dilated residual 1D CNN with temporal attention and two heads."""

    def __init__(
        self,
        in_dim: int = FRAME_DIM,
        width: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4),
        num_types: int = len(VEHICLE_TYPES),
        grid_dim: int = 0,
    ) -> None:
        """Build the convolutional encoder."""
        super().__init__(in_dim, grid_dim)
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
        h = h + F.pad(d, (1, 0))
        for block in self.blocks:
            h = h + block(h)
        h = h.transpose(1, 2)
        ctx, weights = self.attention(h, mask)
        type_logits, light_logit = self.heads(ctx)
        type_logits, light_logit = self.scale_logits(type_logits, light_logit)
        return type_logits, light_logit, weights


class TemporalTwoStreamTCN(_Base):
    """Disentangled appearance + dynamic-flicker temporal CNN (``tcn2``).

    * **Type branch**: pools standardised visual embeddings ``x[..., :embed_dim]``
      with masked temporal attention to classify the vehicle type.
    * **Light branch**: never sees the static vehicle embedding. Instead it
      operates on photometric features ``f_t``, masked finite differences
      ``(f_t - f_{t-1}) * m_t * m_{t-1}``, demeaned fluctuations ``f_t - mean(f)``,
      and frame-to-frame cosine shifts of the raw embedding
      ``(1 - cos(e_t, e_{t-1})) * m_t * m_{t-1}``. When frames are static
      (parked or lights-off emergency vehicle), all temporal delta channels
      vanish identically instead of leaking vehicle appearance into ``P(light)``.
    * ``static_flash=False`` (``tcn2d``) also drops the absolute photometric level
      ``f_t``: a window frozen on a lit frame then looks exactly like one frozen
      on an unlit frame.
    """

    def __init__(
        self,
        in_dim: int = FRAME_DIM,
        embed_dim: int = EMBED_DIM,
        width: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4),
        num_types: int = len(VEHICLE_TYPES),
        static_flash: bool = True,
        grid_dim: int = 0,
        band: bool = False,
        window: int = WINDOW,
        fps: float = 15.0,
    ) -> None:
        """Build separate appearance and dynamic-light streams.

        With ``grid_dim`` > 0 the light stream also gets the intra-frame grid
        difference (current minus previous video frame). With ``band`` it adds
        the 1-5 Hz band power of every flash channel over the window, computed
        with a fixed DFT basis (plain matmuls, OpenVINO friendly).
        """
        super().__init__(in_dim, grid_dim)
        self.static_flash = static_flash
        self.band = bool(band)
        if in_dim <= embed_dim:
            raise ValueError(f"in_dim ({in_dim}) must exceed embed_dim ({embed_dim})")
        self.embed_dim = embed_dim
        self.flash_dim = in_dim - embed_dim

        # Stream 1: visual vehicle-type stream.
        self.type_proj = nn.Sequential(nn.Linear(embed_dim, width), nn.LayerNorm(width), nn.GELU())
        self.type_att = TemporalAttention(width)
        self.type_head = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(width, num_types),
        )

        # Stream 2: dynamic light-flicker TCN stream ((3 or 2) * flash_dim + emb_delta + mask).
        half = self.grid_dim // 2
        if self.grid_dim and (self.grid_dim % 2 or half != GRID_DIM):
            raise ValueError(f"grid_dim must be 2 * {GRID_DIM}, got {self.grid_dim}")
        dyn_in = (3 if static_flash else 2) * self.flash_dim + 2 + half
        self.light_proj = nn.Conv1d(dyn_in, width, 1)
        self.light_blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 3, padding=d, dilation=d),
                nn.BatchNorm1d(width),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Conv1d(width, width, 1),
            )
            for d in dilations
        )
        self.light_att = TemporalAttention(width)
        self.light_head = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(width, 1),
        )
        if self.band:
            cos, sin, _ = band_energy_basis(window, fps)
            self.register_buffer("dft_cos", torch.from_numpy(cos))
            self.register_buffer("dft_sin", torch.from_numpy(sin))
            n_band = cos.shape[1]
            band_in = (self.flash_dim + half) + n_band
            self.band_proj = nn.Sequential(nn.Linear(band_in, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))

    def _band_features(self, sig: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """1-5 Hz band power of masked, demeaned channels ``sig`` (B, T, C).

        Returns per-channel log power summed over the band (C values) and the
        per-frequency maximum over channels (K values).
        """
        mm = m.unsqueeze(-1)
        mean = (sig * mm).sum(1, keepdim=True) / mm.sum(1, keepdim=True).clamp_min(1.0)
        x = ((sig - mean) * mm).transpose(1, 2)  # (B, C, T)
        re = x @ self.dft_cos
        im = x @ self.dft_sin
        power = (re * re + im * im) / x.shape[-1]  # (B, C, K)
        per_ch = torch.log1p(power.sum(-1))
        per_k = torch.log1p(power.amax(1))
        return torch.cat([per_ch, per_k], dim=-1)

    def _dynamic_features(self, x_raw: torch.Tensor, x_norm: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Construct strictly photometric + temporal-variation channels ``(B, C_dyn, T)``."""
        m = (mask >= 0.5).to(x_norm.dtype)
        pair_m = m[:, 1:] * m[:, :-1]  # 1 only where two consecutive slots are both valid

        f = x_norm[..., self.embed_dim :] * m.unsqueeze(-1)
        df = torch.zeros_like(f)
        df[:, 1:] = (f[:, 1:] - f[:, :-1]) * pair_m.unsqueeze(-1)

        denom = m.sum(dim=1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
        f_mean = f.sum(dim=1, keepdim=True) / denom
        f_centered = (f - f_mean) * m.unsqueeze(-1)

        emb_raw = F.normalize(x_raw[..., : self.embed_dim], dim=-1, eps=1e-6)
        cos_step = (emb_raw[:, 1:] * emb_raw[:, :-1]).sum(dim=-1)
        emb_delta = torch.zeros_like(m)
        emb_delta[:, 1:] = (1.0 - cos_step).clamp_min(0.0) * pair_m * 10.0

        parts = [f, df, f_centered] if self.static_flash else [df, f_centered]
        if self.grid_dim:
            parts.append(self._intra(x_raw, m))
        dyn = torch.cat([*parts, emb_delta.unsqueeze(-1), m.unsqueeze(-1)], dim=-1)
        return dyn.transpose(1, 2)

    def _intra(self, x_raw: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Intra-frame grid change (current minus previous video frame) in units of the feature std."""
        half = self.grid_dim // 2
        cur = x_raw[..., self.in_dim - self.grid_dim : self.in_dim - half]
        prev = x_raw[..., self.in_dim - half :]
        std = self.feat_std[self.in_dim - self.grid_dim : self.in_dim - half]
        return (cur - prev) / std * m.unsqueeze(-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(type_logits, light_logit, light_attention)`` for ``x`` (B, T, D)."""
        x_norm = self.normalize(x, mask)

        # Appearance -> vehicle type
        h_type = self.type_proj(x_norm[..., : self.embed_dim])
        ctx_type, _ = self.type_att(h_type, mask)
        type_logits = self.type_head(ctx_type)

        # Dynamic photometry -> active lights
        h_light = self.light_proj(self._dynamic_features(x, x_norm, mask))
        for block in self.light_blocks:
            h_light = h_light + block(h_light)
        ctx_light, light_weights = self.light_att(h_light.transpose(1, 2), mask)
        if self.band:
            m = (mask >= 0.5).to(x_norm.dtype)
            sig = x_norm[..., self.embed_dim :] * m.unsqueeze(-1)
            if self.grid_dim:
                sig = torch.cat([sig, self._intra(x, m)], dim=-1)
            ctx_light = ctx_light + self.band_proj(self._band_features(sig, m))
        light_logit = self.light_head(ctx_light).squeeze(-1)

        type_logits, light_logit = self.scale_logits(type_logits, light_logit)
        return type_logits, light_logit, light_weights


class TemporalGRU(_Base):
    """Bidirectional GRU with temporal attention and two heads (comparison baseline)."""

    def __init__(
        self,
        in_dim: int = FRAME_DIM,
        hidden: int = 64,
        num_types: int = len(VEHICLE_TYPES),
    ) -> None:
        """Build the recurrent encoder."""
        super().__init__(in_dim)
        self.proj = nn.Linear(in_dim + 1, hidden * 2)
        self.gru = nn.GRU(hidden * 2, hidden, batch_first=True, bidirectional=True)
        self.attention = TemporalAttention(hidden * 2)
        self.heads = _Heads(hidden * 2, num_types)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(type_logits, light_logit, attention)`` for ``x`` (B, T, D)."""
        x = self.normalize(x, mask)
        h, _ = self.gru(torch.relu(self.proj(torch.cat([x, mask.unsqueeze(-1)], dim=-1))))
        ctx, weights = self.attention(h, mask)
        type_logits, light_logit = self.heads(ctx)
        type_logits, light_logit = self.scale_logits(type_logits, light_logit)
        return type_logits, light_logit, weights


def build_temporal(kind: str, **kwargs) -> _Base:
    """Create a temporal model by name (``tcn``, ``tcn2``, ``tcn2d`` or ``gru``)."""
    if kind == "tcn":
        return TemporalTCN(**kwargs)
    if kind == "tcn2":
        return TemporalTwoStreamTCN(**kwargs)
    if kind == "tcn2d":
        return TemporalTwoStreamTCN(static_flash=False, **kwargs)
    if kind == "gru":
        return TemporalGRU(**kwargs)
    raise ValueError(f"unknown temporal model: {kind}")


__all__ = [
    "FRAME_DIM",
    "WINDOW",
    "TemporalTCN",
    "TemporalTwoStreamTCN",
    "TemporalGRU",
    "build_temporal",
    "from_checkpoint",
]


def from_checkpoint(ckpt: dict) -> _Base:
    """Rebuild a temporal model from a training checkpoint (kind, width, dims, temperatures)."""
    kind, width = ckpt["kind"], ckpt.get("width", 128)
    in_dim = int(ckpt.get("in_dim", ckpt["state_dict"]["feat_mean"].numel()))
    kwargs: dict = {"in_dim": in_dim}
    if kind in ("tcn", "tcn2", "tcn2d"):
        kwargs["width"] = width
        if int(ckpt.get("grid_dim", 0)):
            kwargs["grid_dim"] = int(ckpt["grid_dim"])
        if kind in ("tcn2", "tcn2d"):
            kwargs["embed_dim"] = int(ckpt.get("embed_dim", EMBED_DIM))
            if ckpt.get("band"):
                kwargs["band"] = True
                kwargs["window"] = int(ckpt.get("window", WINDOW))
    else:
        kwargs["hidden"] = width // 2
    model = build_temporal(kind, **kwargs)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    if "temp_type" in ckpt or "temp_light" in ckpt:
        model.set_temperature(ckpt.get("temp_type", 1.0), ckpt.get("temp_light", 1.0))
    return model.eval()
