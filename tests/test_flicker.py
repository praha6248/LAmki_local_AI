"""Tests of the threshold-free flicker grid and the grid-aware two-stream TCN."""

import numpy as np
import torch

from ev_pipeline.flicker import COLS, GRID_DIM, NUM_GRID_FEATURES, ROWS, flicker_grid, heatmap_from_window
from ev_pipeline.models.temporal import build_temporal, from_checkpoint
from training.train_temporal import freeze


def _frame(on: bool) -> np.ndarray:
    """Grey frame with a vehicle box at (100..300, 100..200); a blue lamp on the roof when ``on``."""
    f = np.full((360, 480, 3), 90, np.uint8)
    f[100:200, 100:300] = 60
    if on:
        f[100:115, 260:290] = (255, 80, 20)
    return f


def test_grid_shape_and_static_previous():
    box = (100, 100, 300, 200)
    g = flicker_grid(_frame(True), None, box)
    assert g.shape == (NUM_GRID_FEATURES,)
    np.testing.assert_allclose(g[:GRID_DIM], g[GRID_DIM:])
    g2 = flicker_grid(_frame(True), _frame(False), box)
    assert np.abs(g2[:GRID_DIM] - g2[GRID_DIM:]).max() > 0.05


def test_heatmap_locates_flashing_cell():
    box = (100, 100, 300, 200)
    frames = [_frame(i % 4 < 2) for i in range(16)]  # 3.75 Hz at 15 fps
    grids = np.stack([flicker_grid(f, p, box) for f, p in zip(frames, [None] + frames[:-1])])
    energy, freq, _ = heatmap_from_window(grids)
    assert energy.shape == (ROWS, COLS)
    r, c = np.unravel_index(energy.argmax(), energy.shape)
    assert r == 0 and c >= COLS // 2
    assert 2.5 <= freq[r, c] <= 5.0


def test_band_model_roundtrip_and_freeze():
    model = build_temporal("tcn2d", in_dim=128 + 12 + NUM_GRID_FEATURES, grid_dim=NUM_GRID_FEATURES, band=True).eval()
    x, m = torch.randn(2, 16, model.in_dim), torch.ones(2, 16)
    ckpt = {"kind": "tcn2d", "width": 128, "in_dim": model.in_dim, "grid_dim": NUM_GRID_FEATURES, "band": True,
            "window": 16, "state_dict": model.state_dict()}
    with torch.no_grad():
        assert torch.allclose(model(x, m)[1], from_checkpoint(ckpt)(x, m)[1])
    fz = freeze(x, m, grid_dim=NUM_GRID_FEATURES)
    half = NUM_GRID_FEATURES // 2
    assert torch.allclose(fz[..., -half:], fz[..., -NUM_GRID_FEATURES:-half])


def test_heatmap_overlay_and_mask_fallback():
    from ev_pipeline.annotate import draw_flicker_heatmap
    from ev_pipeline.detection import FlickerHeatmap
    from ev_pipeline.flicker import mask_heatmap

    masks = [np.zeros((32, 32), np.uint8) for _ in range(16)]
    for i, mk in enumerate(masks):
        if i % 4 < 2:
            mk[2:5, 20:26] = 1
    trace = [1.0 if i % 4 < 2 else 0.0 for i in range(16)]
    energy, freq = mask_heatmap(masks, trace)
    assert energy[3, 22] > 0 and energy[20, 5] == 0
    assert 3.0 <= freq[0, 0] <= 4.5
    frame = np.zeros((200, 300, 3), np.uint8)
    hm = FlickerHeatmap((50, 40, 250, 160), energy / energy.max(), freq, "mask")
    draw_flicker_heatmap(frame, hm)
    assert frame[40:160, 50:250].any() and not frame[:30].any()
