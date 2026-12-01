"""Detector process for the CARLA closed-loop simulation.

Runs in the project environment (OpenVINO, models) while the simulation runs in the
CARLA client environment; frames come in on stdin and results go out on stdout, so
the two never share a Python interpreter.

Protocol (binary, little endian):
  stdin : one header line ``{"width": W, "height": H, "fps": F}\\n``, then per frame
          ``W*H*3`` bytes of BGR pixels.
  stdout: one JSON line per frame: ``{"vehicles": [...], "emergency": bool | null,
          "lights": bool | null, "tracks": {...}, "ms": float}``.

Any detector can be plugged in with ``--factory module:callable``. The callable gets
the parsed ``--models-dir`` and returns an object with ``detect(frame) -> list[Detection]``
(see ``ev_pipeline.detection.Detector``), optionally ``start_video(fps)``,
``independent_alerts`` and ``track_debug``. The default builds variant A.

Edge mode (optional ``"edge"`` object in the header) turns the worker into the camera node of a
junction: it debounces the alarm, estimates approach direction and ETA of every track
(``ev_pipeline.approach``) and publishes one decision per frame over MQTT on
``lamki/<junction>/detections``::

  {"frame": i, "t": sim_time_s, "alarm_raw": bool, "alarm": bool (debounced), "lights": bool,
   "emergency": bool, "ev": {"track_id", "direction", "eta_s", "speed_mps", "distance_to_stop_m", ...} | null,
   "detector_ms": float, "published_unix": wall_clock}

Header keys of ``"edge"``: ``junction``, ``mqtt`` (host:port), ``alarm`` (lights / vehicle / any),
``debounce`` (frames), ``approach`` (``ApproachConfig`` fields).
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def variant_a(models_dir: Path):
    """Default detector: variant A (YOLO + ByteTrack + embedding/flash TCN) as used by the app."""
    from ev_pipeline.variants import EdgeConfig, EmbeddingTemporalDetector

    return EmbeddingTemporalDetector(EdgeConfig(models_dir=models_dir))


def load_factory(spec: str):
    """Resolve ``module:callable``."""
    mod, _, name = spec.partition(":")
    return getattr(importlib.import_module(mod), name)


def _jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (tuple, list)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v


class Edge:
    """Camera node of a junction: debounce, approach/ETA per track and MQTT publishing."""

    def __init__(self, cfg: dict, size: tuple[int, int], fps: float):
        from ev_pipeline.approach import ApproachConfig, ApproachEstimator
        from ev_pipeline.mqtt import MqttPublisher

        self.size, self.fps, self.frame = size, fps, -1
        self.junction = cfg.get("junction", "J1")
        self.alarm_kind = cfg.get("alarm", "lights")
        self.debounce = int(cfg.get("debounce", 3))
        self.streak = 0
        self.est = ApproachEstimator(ApproachConfig(**cfg.get("approach", {})), size)
        self.pub = MqttPublisher(cfg["mqtt"], f"lamki/{self.junction}/detections", client_id=f"edge-{self.junction}")
        self.ev_track = None

    def step(self, res: dict) -> dict:
        self.frame += 1
        t = self.frame / self.fps
        tracks = {str(k): v for k, v in res.get("tracks", {}).items()}
        approach = self.est.update(t, {tid: tr["box"] for tid, tr in tracks.items() if tr.get("box")})
        raw = {"lights": bool(res.get("lights")), "vehicle": bool(res.get("emergency")) or bool(res["vehicles"])}
        alarm_raw = raw["lights"] or raw["vehicle"] if self.alarm_kind == "any" else raw[self.alarm_kind]
        self.streak = self.streak + 1 if alarm_raw else 0
        # The emergency track: an alarmed vehicle, else the track with the highest light / type probability.
        cand = [str(v["track_id"]) for v in res["vehicles"] if v.get("track_id") is not None]
        if not cand and alarm_raw and tracks:
            key = "light_prob" if self.alarm_kind != "vehicle" else "emergency_prob"
            cand = [max(tracks, key=lambda k: tracks[k].get(key) or 0.0)]
        if cand:
            self.ev_track = cand[0] if self.ev_track not in cand else self.ev_track
        ev = None
        if self.ev_track is not None and self.ev_track in approach:
            ev = dict(track_id=self.ev_track, **approach[self.ev_track].to_dict())
        msg = {"frame": self.frame, "t": round(t, 4), "alarm_raw": alarm_raw, "alarm": self.streak >= self.debounce,
               "lights": raw["lights"], "emergency": raw["vehicle"], "ev": ev, "detector_ms": res.get("ms")}
        self.pub.publish(self.pub.topic, msg)
        msg["approach"] = {tid: st.to_dict() for tid, st in approach.items()}
        return msg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factory", default=f"{__name__}:variant_a")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="worker %(levelname)s %(name)s: %(message)s")
    factory = variant_a if a.factory.endswith(":variant_a") else load_factory(a.factory)
    det = factory(a.models_dir)
    out = sys.stdout
    header = json.loads(sys.stdin.buffer.readline())
    w, h, fps = int(header["width"]), int(header["height"]), float(header["fps"])
    if hasattr(det, "start_video"):
        det.start_video(fps)
    edge = Edge(header["edge"], (w, h), fps) if header.get("edge") else None
    out.write(json.dumps({"ready": True, "detector": type(det).__name__}) + "\n")
    out.flush()
    n = w * h * 3
    while True:
        buf = sys.stdin.buffer.read(n)
        if len(buf) < n:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
        t0 = time.perf_counter()
        dets = det.detect(frame)
        ms = (time.perf_counter() - t0) * 1000
        em, li = getattr(det, "independent_alerts", (None, None))
        tracks = {
            tid: {k: d.get(k) for k in ("box", "emergency_prob", "light_prob", "updates", "emergency_type",
                                       "emergency_vehicle_detected", "warning_lights_detected")}
            for tid, d in getattr(det, "track_debug", {}).items()
        }
        res = {
            "vehicles": [
                dict(d.to_dict(), vehicle_type=d.vehicle_type, track_id=d.track_id) for d in dets
            ],
            "emergency": em,
            "lights": li,
            "tracks": tracks,
            "ms": round(ms, 2),
        }
        if edge is not None:
            res["edge"] = edge.step(res)
        out.write(json.dumps(_jsonable(res)) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
