"""Tests of the closed-loop pieces that do not need CARLA: approach/ETA estimator, MQTT broker and publisher."""

from __future__ import annotations

import importlib.util
import json
import math
import socket
import threading
import time
from pathlib import Path

import pytest

from ev_pipeline.approach import ApproachConfig, ApproachEstimator, ground_row, horizon_row

ROOT = Path(__file__).resolve().parents[1]
W, H, F, CAM_H = 1280, 720, 600.0, 1.6


def _box(z: float, x: float, veh_h: float = 1.6, veh_w: float = 1.8) -> list[float]:
    """Pixel box of a vehicle at distance z (m) and lateral offset x (m) seen by a level pinhole camera."""
    cx, hz = W / 2 + F * x / z, H / 2
    y1 = hz + F * CAM_H / z
    y0 = y1 - F * veh_h / z
    hw = F * veh_w / z / 2
    return [cx - hw, y0, cx + hw, y1]


def _cfg(stop_z: float | None = 10.0) -> ApproachConfig:
    return ApproachConfig(horizon_y=0.5, stop_line_y=None if stop_z is None else (H / 2 + F * CAM_H / stop_z) / H,
                          focal_px=F, camera_height_m=CAM_H, image_height_px=H)


def _run(z0, vz, x0=3.0, vx=0.0, seconds=1.5, cfg=None):
    est = ApproachEstimator(cfg or _cfg(), (W, H))
    st = None
    for i in range(int(seconds * 30)):
        t = i / 30
        st = est.update(t, {1: _box(z0 - vz * t, x0 + vx * t)})[1]
    return st, z0 - vz * (seconds - 1 / 30)


def test_approaching_eta_and_speed():
    st, z = _run(60.0, 12.0)
    assert st.direction == "approaching" and st.approaching
    assert st.eta_s == pytest.approx((z - 10.0) / 12.0, rel=0.05)
    assert st.speed_mps == pytest.approx(12.0, rel=0.05)
    assert st.distance_to_stop_m == pytest.approx(z - 10.0, rel=0.05)


def test_receding_and_stationary():
    assert _run(20.0, -10.0)[0].direction == "receding"
    assert _run(30.0, 0.0)[0].direction == "stationary"


def test_crossing_is_not_approaching():
    st, _ = _run(25.0, 0.5, x0=-8.0, vx=10.0)
    assert st.direction == "crossing" and not st.approaching


def test_camera_plane_ttc_without_stop_line():
    st, z = _run(40.0, 10.0, cfg=_cfg(None))
    assert st.eta_s == pytest.approx(z / 10.0, rel=0.05)


def test_geometry_helpers():
    assert horizon_row(90, 0.0, W, H) == pytest.approx(0.5)
    assert horizon_row(90, -2.0, W, H) < 0.5  # looking down moves the horizon up
    f = W / (2 * math.tan(math.radians(45)))
    assert ground_row(10.0, 1.5, 90, 0.0, W, H) == pytest.approx((H / 2 + f * 0.15) / H)


def _load_broker():
    spec = importlib.util.spec_from_file_location("mqtt_broker", ROOT / "sim" / "carla" / "mqtt_broker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_topic_matching():
    tm = _load_broker().topic_matches
    assert tm("lamki/+/signal", "lamki/J1/signal")
    assert tm("lamki/#", "lamki/J1/detections")
    assert not tm("lamki/+/signal", "lamki/J1/detections")
    assert not tm("lamki/J1", "lamki/J1/x")


def test_publisher_through_minimal_broker():
    mqtt = pytest.importorskip("paho.mqtt.client")
    import asyncio

    from ev_pipeline.detection import FrameResult
    from ev_pipeline.mqtt import MqttPublisher

    broker = _load_broker()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    loop = asyncio.new_event_loop()
    threading.Thread(target=lambda: loop.run_until_complete(broker.serve("127.0.0.1", port)), daemon=True).start()
    for _ in range(50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.05)
    got = []
    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="test-sub")
    sub.on_message = lambda c, u, m: got.append((m.topic, json.loads(m.payload)))
    sub.connect("127.0.0.1", port)
    sub.subscribe("lamki/#", 1)
    sub.loop_start()
    time.sleep(0.2)
    pub = MqttPublisher(f"127.0.0.1:{port}", "lamki/test")
    for i in range(3):
        pub.write(FrameResult(frame_index=i, timestamp_ms=i * 33.3))
    pub.close({"frames": 3})
    time.sleep(0.3)
    sub.loop_stop()
    topics = [t for t, _ in got]
    assert topics.count("lamki/test") == 3
    assert "lamki/test/alert" in topics and "lamki/test/summary" in topics
    assert all("published_unix" in p for _, p in got)
