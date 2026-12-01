"""Unit tests of the edge architecture building blocks."""

import numpy as np
import pytest

from ev_pipeline.cascade import (
    NUM_CASCADE,
    NUM_PHOTO,
    CascadeDecider,
    HysteresisConfig,
    LogisticModel,
    TrackPhotometry,
    cascade_features,
)
from ev_pipeline.detection import Detection, FrameResult
from ev_pipeline.flash import NUM_FLASH_FEATURES, FlashAnalyzer
from ev_pipeline.tracking import VehicleTracker
from ev_pipeline.variants import EdgeConfig, EmbeddingTemporalDetector, _TrackBuffer
from src.evd.report import AnalysisLog


def _vehicle(lamp_on: bool, color=(255, 60, 0)) -> np.ndarray:
    """Synthetic grey vehicle crop with an optional saturated blue roof lamp (BGR)."""
    img = np.full((80, 120, 3), 90, np.uint8)
    if lamp_on:
        img[4:12, 40:80] = color
    return img


def test_flash_detects_blue_lamp():
    """A lit blue roof lamp produces blue share and brightness; an unlit one does not."""
    fa = FlashAnalyzer()
    on, mask = fa.analyze(_vehicle(True))
    off, _ = fa.analyze(_vehicle(False))
    assert on.shape == (NUM_FLASH_FEATURES,)
    assert on[0] > 0.01 and on[3] > 0.5
    assert mask[:12].any()
    assert not off.any()


def test_flash_handles_tiny_crop():
    """Degenerate crops return zero features."""
    feats, _ = FlashAnalyzer().analyze(np.zeros((2, 2, 3), np.uint8))
    assert not feats.any()


def test_photometry_and_cascade_flicker():
    """A 4 Hz flicker yields a higher T3 band ratio than a constant lamp."""
    fps = 30.0
    flick, const = TrackPhotometry(), TrackPhotometry()
    fl_f, fl_lr, co_f, co_lr = [], [], [], []
    for i in range(45):
        roi_on = int(i / fps * 4 * 2) % 2 == 0
        f, _, lr = flick(np.ascontiguousarray(_vehicle(roi_on)[:40]))
        fl_f.append(f), fl_lr.append(lr)
        f, _, lr = const(np.ascontiguousarray(_vehicle(True)[:40]))
        co_f.append(f), co_lr.append(lr)
    a = cascade_features(np.array(fl_f), np.array(fl_lr), fps)
    b = cascade_features(np.array(co_f), np.array(co_lr), fps)
    assert a.shape == (NUM_CASCADE,) and len(fl_f[0]) == NUM_PHOTO
    assert a[3] > b[3]  # T2 colour std
    assert a[8] > b[8]  # T3 band power ratio


def test_hysteresis_attack_and_release():
    """The decider needs ``attack`` frames to switch on and ``release`` frames to switch off."""
    model = LogisticModel(np.zeros(NUM_CASCADE, np.float32), np.ones(NUM_CASCADE, np.float32), np.zeros(NUM_CASCADE, np.float32), 5.0)
    cfg = HysteresisConfig(attack=2, release=3, min_track_age=1, min_bar_width=0.0)
    dec = CascadeDecider(model, cfg=cfg)
    frame = np.full((200, 200, 3), 90, np.uint8)
    frame[20:30, 60:140] = (255, 60, 0)
    box = (40, 20, 160, 180)
    states = [dec.update(1, frame, box, 30.0)[0] for _ in range(3)]
    assert states == [False, True, True]
    dec.light_model = LogisticModel(model.mean, model.std, model.coef, -5.0)
    states = [dec.update(1, frame, box, 30.0)[0] for _ in range(3)]
    assert states == [True, True, False]


def test_tracker_extrapolates_between_detections():
    """Skipped frames keep the track id and move the box with the estimated velocity."""
    tr = VehicleTracker(frame_rate=30, detect_every=1)
    size = (480, 640)
    for x in (100, 110, 120):
        tracks = tr.update(np.array([[x, 100, x + 80, 160]], np.float32), np.array([0.9], np.float32), size)
    assert len(tracks) == 1
    pred = tr.predict(size)
    assert pred[0].track_id == tracks[0].track_id
    assert pred[0].box[0] > tracks[0].box[0]


def test_json_schema_with_lightbar():
    """Diagnostic fields stay out of the JSON output; the light-bar box is separate."""
    det = Detection(box_2d=(1, 2, 30, 40), confidence=0.9, lightbar_box_2d=(5, 2, 20, 8), vehicle_type="police", track_id=3, flash_trace=(0.1, 0.2))
    data = FrameResult(0, 0.0, [det]).to_dict()
    assert data["emergency_active"] is True
    assert data["vehicles"] == [{"confidence": 0.9, "box_2d": [1, 2, 30, 40], "lightbar_box_2d": [5, 2, 20, 8]}]


@pytest.mark.parametrize("kind", ["tcn", "gru"])
def test_temporal_models_mask(kind):
    """Masked frames get zero attention and outputs have the expected shapes."""
    torch = pytest.importorskip("torch")
    from ev_pipeline.models.temporal import FRAME_DIM, build_temporal

    model = build_temporal(kind).eval()
    x, m = torch.randn(2, 16, FRAME_DIM), torch.ones(2, 16)
    m[0, :6] = 0
    with torch.no_grad():
        t, l, a = model(x, m)
    assert t.shape == (2, 5) and l.shape == (2,) and a.shape == (2, 16)
    assert float(a[0, :6].sum()) < 1e-3


@pytest.mark.parametrize(("vehicle_score", "lights_score", "expected"), [
    (0.9, 0.1, (True, False, False)),
    (0.1, 0.9, (False, True, False)),
    (0.9, 0.9, (True, True, True)),
    (0.1, 0.1, (False, False, False)),
])
def test_temporal_alarms_are_independent(vehicle_score, lights_score, expected):
    detector = EmbeddingTemporalDetector.__new__(EmbeddingTemporalDetector)
    detector.cfg = EdgeConfig(threshold=0.45, attack=1, release=2, min_updates=4)
    track = _TrackBuffer(p_emergency=vehicle_score, p_light=lights_score, score=vehicle_score * lights_score)
    for count in range(1, 5):
        track.updates = count
        detector._update_alarms(track)
        if count < 4:
            assert track.emergency.active is expected[0]
            assert not track.warning_lights.active
    assert (track.emergency.active, track.warning_lights.active, track.combined.active) == expected

    track.p_emergency = track.p_light = track.score = 0.0
    detector._update_alarms(track)
    assert (track.emergency.active, track.warning_lights.active, track.combined.active) == expected
    detector._update_alarms(track)
    assert not (track.emergency.active or track.warning_lights.active or track.combined.active)


def test_report_keeps_separate_alarm_intervals():
    log = AnalysisLog("clip.mp4")
    for frame, (vehicle, lights) in enumerate([(True, False), (True, True), (False, True), (False, False)]):
        result = FrameResult(frame, frame * 100, emergency_vehicle_detected=vehicle, warning_lights_detected=lights)
        log.add({**result.to_dict(), "t_s": frame / 10, "src_fps": 10, "tracks": []})

    report = log.to_report()
    assert not report["emergency_active"]
    assert report["alarms"] == {
        "emergency_vehicle_detected": {"first_s": 0.0, "intervals": [{"start_s": 0.0, "end_s": 0.2}]},
        "warning_lights_detected": {"first_s": 0.1, "intervals": [{"start_s": 0.1, "end_s": 0.3}]},
    }
    assert log.alarms_at(2) == {"emergency_vehicle_detected": False, "warning_lights_detected": True}
