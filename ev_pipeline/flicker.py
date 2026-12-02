"""Threshold-free flicker grid of a vehicle box (path B, variant "grid").

The threshold-based flash features (:mod:`ev_pipeline.flash`) are all zero when
the lamps do not exceed an adaptive brightness threshold (daylight, weak or
distant beacons). The flicker grid instead describes the upper part of the
track box by a coarse ``ROWS x COLS`` grid of photometric means, without any
threshold:

* ``V``: mean brightness ``max(R, G, B) / 255``;
* blue chroma: mean ``(B - (R + G) / 2) / 255``;
* red chroma: mean ``(R - (G + B) / 2) / 255``.

The same grid is also measured on the *previous video frame* with the same box.
The difference of the two is a 30 fps flicker cue (at 30 fps sources) that is
free of box jitter, while the temporal window stays at 15 fps.

Per sampled frame the vector is ``[grid(frame), grid(previous frame)]`` with
``2 * ROWS * COLS * 3`` = 96 values. Layout of one grid: cell-major, i.e.
``[cell0_V, cell0_blue, cell0_red, cell1_V, ...]`` with cells in row-major order.
"""

from __future__ import annotations

import cv2
import numpy as np

ROWS = 2
COLS = 8
CHANNELS = ("v", "blue", "red")
TOP_FRACTION = 0.6
GRID_CELLS = ROWS * COLS
GRID_DIM = GRID_CELLS * len(CHANNELS)
NUM_GRID_FEATURES = 2 * GRID_DIM


def _cell_means(roi: np.ndarray) -> np.ndarray:
    """Return ``(GRID_DIM,)`` cell means of V, blue and red chroma of a BGR ROI."""
    if roi is None or roi.size == 0 or min(roi.shape[:2]) < 2:
        return np.zeros(GRID_DIM, np.float32)
    # INTER_AREA down-sampling to (COLS, ROWS) is exactly the per-cell mean.
    small = cv2.resize(roi.astype(np.float32), (COLS * 4, ROWS * 4), interpolation=cv2.INTER_AREA)
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    v = np.maximum(np.maximum(b, g), r)
    blue = b - 0.5 * (r + g)
    red = r - 0.5 * (g + b)
    chans = np.stack([v, blue, red], -1) / 255.0
    cells = chans.reshape(ROWS, 4, COLS, 4, 3).mean(axis=(1, 3))
    return cells.reshape(-1).astype(np.float32)


def grid_roi(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
    """Upper ``TOP_FRACTION`` of a pixel ``xyxy`` box, clipped to the frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = int(max(0, min(w, round(x1)))), int(max(0, min(w, round(x2))))
    y1 = int(max(0, min(h, round(y1))))
    y2 = int(max(0, min(h, round(y1 + (box[3] - box[1]) * TOP_FRACTION))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2]


def flicker_grid(
    frame: np.ndarray,
    prev_frame: np.ndarray | None,
    box: tuple[float, float, float, float],
) -> np.ndarray:
    """Return the ``(NUM_GRID_FEATURES,)`` flicker vector of a pixel box.

    ``prev_frame`` is the previous decoded video frame (not the previous sample);
    when it is missing or has another size, the current grid is repeated, which
    means "no intra-frame change".
    """
    cur = _cell_means(grid_roi(frame, box))
    if prev_frame is None or prev_frame.shape != frame.shape:
        prev = cur
    else:
        prev = _cell_means(grid_roi(prev_frame, box))
    return np.concatenate([cur, prev]).astype(np.float32)


def band_energy_basis(window: int, fps: float = 15.0, band: tuple[float, float] = (1.0, 5.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed real DFT basis ``(cos, sin, freqs)`` restricted to ``band`` Hz.

    ``cos`` and ``sin`` have shape ``(window, K)``; multiplying a demeaned
    ``(..., window)`` signal by them gives the Fourier coefficients of the K
    frequencies of the band. A plain matmul exports to OpenVINO.
    """
    freqs = np.fft.rfftfreq(window, d=1.0 / fps)
    keep = np.where((freqs >= band[0] - 1e-6) & (freqs <= band[1] + 1e-6))[0]
    t = np.arange(window)[:, None]
    ang = 2 * np.pi * t * keep[None, :] / window
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32), freqs[keep].astype(np.float32)


def heatmap_from_window(grids: np.ndarray, mask: np.ndarray | None = None, fps: float = 15.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-cell 1-5 Hz flicker energy of a window of grid vectors (explainability).

    ``grids`` is ``(T, NUM_GRID_FEATURES)`` or ``(T, GRID_DIM)``; returns
    ``(energy (ROWS, COLS), dominant_freq_hz (ROWS, COLS), freqs)`` where the
    energy sums V and both chroma channels plus the intra-frame difference.
    """
    g = np.asarray(grids, np.float32)
    if mask is not None:
        g = g[np.asarray(mask) > 0.5]
    t = len(g)
    if t < 4:
        z = np.zeros((ROWS, COLS), np.float32)
        return z, z, np.zeros(0, np.float32)
    cur = g[:, :GRID_DIM].reshape(t, GRID_CELLS, 3)
    cos, sin, freqs = band_energy_basis(t, fps)
    sig = cur - cur.mean(0, keepdims=True)
    re = np.einsum("tcd,tk->cdk", sig, cos)
    im = np.einsum("tcd,tk->cdk", sig, sin)
    power = (re**2 + im**2).sum(1) / t  # (cells, K)
    energy = power.sum(1)
    if g.shape[1] >= 2 * GRID_DIM:
        intra = np.abs(g[:, :GRID_DIM] - g[:, GRID_DIM : 2 * GRID_DIM]).reshape(t, GRID_CELLS, 3).sum(2).mean(0)
        energy = energy + intra**2
    dom = freqs[power.argmax(1)] if len(freqs) else np.zeros(GRID_CELLS, np.float32)
    return energy.reshape(ROWS, COLS), dom.reshape(ROWS, COLS).astype(np.float32), freqs


def flicker_stats(grids: np.ndarray, fps: float = 15.0) -> dict[str, float]:
    """Training-free flash evidence of a window of grid vectors ``(T, NUM_GRID_FEATURES)``.

    * ``chroma_band``: largest per-cell 1-5 Hz power of the blue + red chroma signals
      (beacons switch a coloured lamp on and off; an unlit roof stays flat);
    * ``v_band``: the same for brightness V;
    * ``band_ratio``: share of the non-DC chroma power that falls in 1-5 Hz, in the
      cell with the largest ``chroma_band``;
    * ``intra``: largest per-cell mean absolute chroma change between a frame and the
      previous video frame (30 fps cue, free of box jitter).
    """
    g = np.asarray(grids, np.float32)
    t = len(g)
    zero = {"chroma_band": 0.0, "v_band": 0.0, "band_ratio": 0.0, "intra": 0.0}
    if t < 4:
        return zero
    cur = g[:, :GRID_DIM].reshape(t, GRID_CELLS, 3)
    sig = cur - cur.mean(0, keepdims=True)
    cos, sin, _ = band_energy_basis(t, fps)
    band = (np.einsum("tcd,tk->cdk", sig, cos) ** 2 + np.einsum("tcd,tk->cdk", sig, sin) ** 2).sum(2) / t  # (cells, 3)
    total = (sig ** 2).sum(0)                                                                          # (cells, 3), Parseval: 2x one-sided power
    chroma_band = band[:, 1] + band[:, 2]
    k = int(chroma_band.argmax())
    out = {"chroma_band": float(chroma_band[k]), "v_band": float(band[:, 0].max()),
           "band_ratio": float(2.0 * chroma_band[k] / (total[k, 1] + total[k, 2] + 1e-9))}
    if g.shape[1] >= 2 * GRID_DIM:
        prev = g[:, GRID_DIM:2 * GRID_DIM].reshape(t, GRID_CELLS, 3)
        out["intra"] = float(np.abs(cur[..., 1:] - prev[..., 1:]).sum(2).mean(0).max())
    else:
        out["intra"] = 0.0
    return out


def mask_heatmap(masks: list[np.ndarray], trace: list[float] | None = None, fps: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    """Fallback explanation from thresholded flash masks (models without a flicker grid).

    ``masks`` are the per-sample binary accumulation grids of the track; the
    energy of a pixel is the share of frames in which it switched state. One
    dominant 1-5 Hz frequency of the track's flash ``trace`` is used for all cells.
    """
    stack = np.stack(masks).astype(np.float32)
    energy = np.abs(np.diff(stack, axis=0)).mean(0) if len(stack) > 1 else stack[0]
    freq = 0.0
    if trace is not None and len(trace) >= 4:
        sig = np.asarray(trace, np.float32)
        cos, sin, freqs = band_energy_basis(len(sig), fps)
        if len(freqs):
            sig = sig - sig.mean()
            power = (sig @ cos) ** 2 + (sig @ sin) ** 2
            freq = float(freqs[int(np.argmax(power))]) if power.max() > 0 else 0.0
    return energy, np.full(energy.shape, freq, np.float32)
