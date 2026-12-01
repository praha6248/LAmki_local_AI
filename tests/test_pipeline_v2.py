"""Tests for pipeline-v2 model, photometry and OpenVINO runtime improvements."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openvino as ov
import pytest
import torch

from ev_pipeline.flash import (
    NUM_EXTENDED_FLASH_FEATURES,
    NUM_FLASH_FEATURES,
    FlashAnalyzer,
)
from ev_pipeline.labels import CIVILIAN
from ev_pipeline.models.student import EmbeddingExport, StudentNet
from ev_pipeline.models.temporal import (
    FRAME_DIM,
    TemporalTCN,
    TemporalTwoStreamTCN,
    build_temporal,
    from_checkpoint,
)
from ev_pipeline.ov_runtime import StudentEmbedder, YoloDetector
from ev_pipeline.variants import EdgeConfig, EmbeddingTemporalDetector, letterbox_batch
from training.build_sequences import load_student
from training.train_temporal import evaluate, freeze, predict

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def test_flash_recovers_blown_out_led_core():
    """Saturated white LED core (S=0, V=255) surrounded by a blue halo is counted as blue."""
    crop = np.full((90, 120, 3), 65, dtype=np.uint8)
    # Faint blue halo around a completely saturated white core.
    crop[4:18, 42:78] = (200, 90, 0)  # BGR blue halo (moderate saturation, below V threshold alone if dim)
    crop[7:15, 48:72] = (255, 255, 255)  # blown-out white core: V=255, S=0

    pure_white = np.full((90, 120, 3), 65, dtype=np.uint8)
    pure_white[7:15, 48:72] = (255, 255, 255)  # white reflection without coloured halo

    fa = FlashAnalyzer()
    feats_led, mask_led = fa.analyze(crop)
    feats_refl, _ = fa.analyze(pure_white)

    assert feats_led.shape == (NUM_FLASH_FEATURES,)
    assert feats_led[0] > 0.02  # blue_share includes the recovered white core
    assert feats_led[3] > 0.85  # blue_brightness reflects the saturated core
    assert mask_led[10, 60] == 1
    assert feats_refl[0] == 0.0  # uncoloured reflection is still rejected


def test_flash_extended_left_right_antiphase_and_reference():
    """Extended 12-D flash mode captures left/right roof asymmetry and rolling baseline."""
    fa = FlashAnalyzer(extended=True)
    left_on = np.full((80, 120, 3), 80, dtype=np.uint8)
    left_on[3:14, 15:45] = (255, 50, 0)
    right_on = np.full((80, 120, 3), 80, dtype=np.uint8)
    right_on[3:14, 75:105] = (0, 30, 255)

    fl, _, med = fa.analyze_with_level(left_on, ref_value=80.0)
    fr, _, _ = fa.analyze_with_level(right_on, ref_value=med)

    assert fl.shape == (NUM_EXTENDED_FLASH_FEATURES,)
    assert fl[10] > 0.05 and fl[11] == 0.0
    assert fr[11] > 0.05 and fr[10] == 0.0


def test_two_stream_tcn_padding_and_openvino_export(tmp_path: Path):
    """TemporalTwoStreamTCN has zero padding-edge jump on frozen inputs and exports cleanly."""
    model = build_temporal("tcn2", in_dim=140, width=64).eval()
    model.set_temperature(1.25, 0.85)

    # Constant frame repeated across a partially padded window: all dynamic deltas must be 0.
    frame = torch.randn(2, 1, 140)
    x = frame.repeat(1, 16, 1)
    m = torch.ones(2, 16)
    m[0, :7] = 0.0
    x = x * m.unsqueeze(-1)

    dyn = model._dynamic_features(x, model.normalize(x, m), m)
    # Channels [flash_dim : 3*flash_dim + 1] are df, f_centered, and emb_delta -> all zero on static input.
    fdim = model.flash_dim
    assert torch.allclose(dyn[:, fdim : 3 * fdim + 1, :], torch.zeros_like(dyn[:, fdim : 3 * fdim + 1, :]), atol=1e-5)

    with torch.no_grad():
        tl_pt, ll_pt, att_pt = model(x, m)
    assert float(att_pt[0, :7].sum()) < 1e-3

    ckpt_path = tmp_path / "temporal_tcn2.pt"
    torch.save(
        {
            "kind": "tcn2",
            "width": 64,
            "window": 16,
            "in_dim": 140,
            "embed_dim": 128,
            "temp_type": 1.25,
            "temp_light": 0.85,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    reloaded = from_checkpoint(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    ov_model = ov.convert_model(
        reloaded,
        example_input=(torch.zeros(2, 16, 140), torch.ones(2, 16)),
        input=[([-1, 16, 140], ov.Type.f32), ([-1, 16], ov.Type.f32)],
    )
    compiled = ov.Core().compile_model(ov_model, "CPU")
    res = compiled.create_infer_request().infer({0: x.numpy(), 1: m.numpy()})
    assert np.allclose(tl_pt.numpy(), res[0], atol=1e-4)
    assert np.allclose(ll_pt.numpy(), res[1], atol=1e-4)


def test_two_stream_suppresses_frozen_fpr_under_scarcity():
    """When emergency lights-off examples are scarce, tcn2 beats single-stream tcn on frozen FPR."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    def make_split(n_em_on: int, n_em_off: int, n_civ: int):
        xs, ms, types, lights = [], [], [], []
        em_proto = rng.normal(1.2, 0.2, size=(128,)).astype(np.float32)
        civ_proto = rng.normal(-0.8, 0.3, size=(128,)).astype(np.float32)
        for _ in range(n_em_on):
            emb = em_proto + rng.normal(0, 0.15, size=(16, 128)).astype(np.float32)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6
            t = np.arange(16, dtype=np.float32)
            wave = ((np.sin(t * 1.4 + rng.uniform(0, 3.14)) > 0).astype(np.float32))[:, None]
            fl = wave * np.array([0.08, 0.04, 0.0, 0.9, 0.85, 0.0], np.float32) + rng.uniform(0, 0.005, (16, 6)).astype(np.float32)
            xs.append(np.concatenate([emb, fl], axis=1))
            ms.append(np.ones(16, np.float32))
            types.append(0)
            lights.append(1)
        for _ in range(n_em_off):
            emb = em_proto + rng.normal(0, 0.15, size=(16, 128)).astype(np.float32)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6
            # Steady red/blue body paint without temporal alternation.
            steady = np.broadcast_to(np.array([0.04, 0.03, 0.0, 0.7, 0.65, 0.0], np.float32), (16, 6)).copy()
            steady += rng.normal(0, 0.002, (16, 6)).astype(np.float32)
            xs.append(np.concatenate([emb, steady], axis=1))
            ms.append(np.ones(16, np.float32))
            types.append(0)
            lights.append(0)
        for _ in range(n_civ):
            emb = civ_proto + rng.normal(0, 0.25, size=(16, 128)).astype(np.float32)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6
            fl = rng.uniform(0, 0.01, (16, 6)).astype(np.float32)
            xs.append(np.concatenate([emb, fl], axis=1))
            ms.append(np.ones(16, np.float32))
            types.append(CIVILIAN)
            lights.append(0)
        n = len(xs)
        return {
            "x": np.stack(xs),
            "m": np.stack(ms),
            "type": np.array(types, np.int64),
            "light": np.array(lights, np.int64),
            "w": np.ones(n, np.float32),
            "src": np.zeros(n, np.int64),
        }

    # Scarce lights-off emergency windows in train (only 4 vs 80 active), rich evaluation set.
    train = make_split(80, 4, 120)
    valid = make_split(40, 30, 60)
    device = torch.device("cpu")
    X = torch.from_numpy(train["x"])
    M = torch.from_numpy(train["m"])
    YT = torch.from_numpy(train["type"])
    YL = torch.from_numpy(train["light"]).float()

    results = {}
    for kind, pair_w in (("tcn", 0.0), ("tcn2", 0.5)):
        torch.manual_seed(0)
        m = build_temporal(kind, in_dim=FRAME_DIM, width=48)
        flat = train["x"][train["m"] > 0]
        m.set_normalization(torch.from_numpy(flat.mean(0)), torch.from_numpy(flat.std(0)))
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
        m.train()
        for _ in range(35):
            tl, ll, _ = m(X, M)
            loss = torch.nn.functional.cross_entropy(tl, YT) + torch.nn.functional.binary_cross_entropy_with_logits(ll, YL)
            if pair_w > 0:
                pos = (YT != CIVILIAN) & (YL > 0.5)
                _, ll_frz, _ = m(freeze(X[pos], M[pos]), M[pos])
                loss = loss + pair_w * torch.nn.functional.softplus(2.5 - (ll[pos] - ll_frz)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        metrics = evaluate(predict(m.eval(), valid, device), valid)
        results[kind] = metrics

    assert results["tcn2"]["decision_video"]["auc"] > 0.98
    assert results["tcn2"]["frozen_fpr"] < 0.05
    assert results["tcn2"]["frozen_fpr"] < results["tcn"]["frozen_fpr"]


def test_subcenter_student_and_legacy_checkpoint():
    """Multi-prototype student runs cleanly and legacy student_best.pt still loads."""
    net = StudentNet("resnet18d", pretrained=False, subcenters=3).eval()
    x = torch.randn(2, 3, 160, 160)
    with torch.no_grad():
        out = net(x)
        emb = EmbeddingExport(net)(x)
    assert out["logits"].shape == (2, 5)
    assert torch.allclose(out["embedding"], emb, atol=1e-6)

    ckpt_file = MODELS_DIR / "student_best.pt"
    if ckpt_file.is_file():
        loaded = load_student(ckpt_file, torch.device("cpu"))
        with torch.no_grad():
            assert loaded(x)["embedding"].shape == (2, 128)


@pytest.mark.skipif(not (MODELS_DIR / "student_int8.xml").is_file(), reason="OpenVINO student IR not present")
def test_student_embedder_dynamic_ppp_matches_baseline():
    """Dynamic-batch u8 PrePostProcessor embedder matches legacy float32 static-batch output."""
    rng = np.random.default_rng(7)
    crops = [rng.integers(0, 256, size=(90, 140, 3), dtype=np.uint8) for _ in range(3)]

    raw_compiled = ov.Core().compile_model(str(MODELS_DIR / "student_int8.xml"), "CPU")
    ref = raw_compiled.create_infer_request().infer({0: letterbox_batch(crops, 160, 8)})[0][:3].copy()

    embedder = StudentEmbedder(MODELS_DIR / "student_int8.xml", "CPU", static_batch=8, max_batch=16)
    got = embedder(crops)

    assert embedder.dynamic is True and embedder.use_ppp is True
    assert got.shape == (3, 128)
    assert np.allclose(ref, got, atol=1e-4)


@pytest.mark.skipif(
    not (MODELS_DIR / "yolo11n_vehicle_ft_int8_openvino_model/yolo11n_vehicle_ft.xml").is_file(),
    reason="OpenVINO YOLO IR not present",
)
def test_track_buffer_survives_short_occlusion():
    """Temporary missed detections within buffer_ttl_s keep the track window and update counter alive."""
    cfg = EdgeConfig(
        models_dir=MODELS_DIR,
        detector_device="CPU",
        embed_device="CPU",
        temporal="tcn_lab" if (MODELS_DIR / "temporal_tcn_lab.xml").is_file() else "tcn",
        buffer_ttl_s=1.0,
    )
    det = EmbeddingTemporalDetector(cfg)
    det.start_video(30.0)
    buf = det._new_buffer(frame_idx=10)
    for _ in range(8):
        buf.feats.append(np.zeros(det.feat_dim, dtype=np.float32))
        buf.masks.append(1.0)
    buf.updates = 4
    buf.active = True
    det.buffers[7] = buf

    # Missed for 4 frames (< 30-frame TTL at 30 FPS): buffer survives with a gap slot.
    det._prune_and_gap_fill(alive=set(), index=14, sampled=True)
    assert 7 in det.buffers
    assert det.buffers[7].updates == 4
    assert det.buffers[7].active is True
    assert det.buffers[7].masks[-1] == 0.0

    # Missed beyond TTL (> 30 frames): buffer is pruned.
    det._prune_and_gap_fill(alive=set(), index=45, sampled=True)
    assert 7 not in det.buffers
