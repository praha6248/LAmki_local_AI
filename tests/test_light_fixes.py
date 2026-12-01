"""Unit tests for manual light-interval loading, chroma rectification and lamp dataset assembly."""

from __future__ import annotations

import json
import numpy as np

from training.build_sequences import load_light_intervals, window_light
from training.flash_signature import ROWS, COLS, CHANNELS, signature


def test_load_light_intervals_reads_stany_lamp_reczne(tmp_path):
    """Manual ``stany_lamp_reczne.csv`` labels (``active`` / ``off``) populate clip light state."""
    (tmp_path / "lampa/wideo/dlugie").mkdir(parents=True)
    (tmp_path / "wideo/dlugie").mkdir(parents=True)
    (tmp_path / "lampa/wideo/dlugie/okna_wideo.jsonl").write_text("")
    (tmp_path / "lampa/wideo/dlugie/sekwencje_migania.jsonl").write_text("")
    (tmp_path / "wideo/dlugie/manifest.csv").write_text(
        "id,klasa,sygnaly_pojazdu\n"
        "ev_209,policja,unknown\n"
        "ev_191,lawety_i_pomoc_drogowa,unknown\n"
        "ev_198,plugi_i_solarki,unknown\n"
    )
    (tmp_path / "wideo/dlugie/stany_lamp_reczne.csv").write_text(
        "id,plik,podzial,stan_reczny\n"
        "ev_209,x.mp4,train,off\n"
        "ev_191,y.mp4,train,off\n"
        "ev_198,z.mp4,valid,active\n"
    )
    intervals_em, active_em = load_light_intervals(tmp_path, labels=tmp_path / "none.csv", include_warning_lights=False)
    assert window_light("ev_209", 0.0, 1.0, intervals_em, active_em) == 0
    assert window_light("ev_191", 0.0, 1.0, intervals_em, active_em) == 0
    # Amber warning vehicle is negative when include_warning_lights=False, positive when True
    assert window_light("ev_198", 0.0, 1.0, intervals_em, active_em) == 0
    intervals_all, active_all = load_light_intervals(tmp_path, labels=tmp_path / "none.csv", include_warning_lights=True)
    assert window_light("ev_198", 0.0, 1.0, intervals_all, active_all) == 1


def test_signature_distinguishes_blue_and_amber_flashes():
    """Positive chroma rectification keeps pure blue flashes out of the amber channel."""
    t, fps = 60, 30.0
    ts = np.arange(t) / fps
    pulse = ((np.sin(2 * np.pi * 2.0 * ts) > 0).astype(np.float32))
    grids = np.zeros((t, ROWS * COLS, len(CHANNELS)), dtype=np.float32)
    grids[:, :, 0] = 0.2 + 0.6 * pulse[:, None]
    # Legacy unrectified encoding: blue = +0.5*pulse, amber = -0.5*pulse
    grids[:, 0, 1] = 0.5 * pulse
    grids[:, 0, 3] = -0.5 * pulse
    sig = signature(grids.reshape(t, -1), fps)
    # share_blue (idx 1) must clearly exceed share_amber (idx 3 == 0 after rectification)
    assert float(sig[1]) > 0.15
    assert float(sig[3]) < 1e-5


def test_omniverse_bbox_projection_and_patterns():
    """3D vehicle/lamp boxes project to valid normalised 2D boxes and flash patterns drive g0..g3."""
    from sim.blender.patterns import Camera, make_pattern, sample_exposure
    from sim.omniverse.replicator_beacons import bbox_corners, project_bbox_norm

    rng = np.random.default_rng(7)
    pat = make_pattern("pl_blue_alternate", rng)
    drv = sample_exposure(pat, Camera(), t_frame=0.02, rows=8)
    assert set(drv.keys()) == {"g0", "g1", "g2", "g3"}
    assert all(v.shape == (8,) for v in drv.values())

    corners = bbox_corners([-2.4, -0.9, 0.0, 2.4, 0.9, 1.6], pos=(0.0, 0.0, -15.0), yaw_rad=0.0)
    # Simple perspective projection looking down -Z (USD camera space)
    proj = np.array(
        [
            [1.2, 0.0, 0.0, 0.0],
            [0.0, 2.1, 0.0, 0.0],
            [0.0, 0.0, -1.0, -1.0],
            [0.0, 0.0, -0.2, 0.0],
        ],
        dtype=np.float64,
    )
    box = project_bbox_norm(corners, proj)
    assert box is not None
    assert 0.0 <= box[0] < box[2] <= 1.0
    assert 0.0 <= box[1] < box[3] <= 1.0


def test_tune_decision_two_threshold_type_gate():
    """``min_type_prob`` suppresses low-type-probability civilian tracks while passing emergency tracks."""
    from training.tune_decision import simulate

    rec = {
        "n": 4,
        "boxes": [{1: (0, 0, 10, 10), 2: (20, 20, 30, 30)}] * 4,
        # (frame, tid, score, p_emergency, p_light)
        "updates": [
            (0, 1, 0.35, 0.50, 0.70),  # civilian false-positive flicker
            (1, 1, 0.35, 0.50, 0.70),
            (0, 2, 0.35, 0.92, 0.38),  # true emergency vehicle with subtle beacon
            (1, 2, 0.35, 0.92, 0.38),
        ],
    }
    no_gate = simulate(rec, thr=0.30, attack=2, release=3, min_updates=2, min_type_prob=0.0)
    gated = simulate(rec, thr=0.30, attack=2, release=3, min_updates=2, min_type_prob=0.85)
    assert no_gate[-1] == {1, 2}
    assert gated[-1] == {2}


