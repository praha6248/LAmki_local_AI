"""Runtime configuration: defaults here, values loaded from configs/default.yaml (or --config)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
# team dataset: mounted at /app/dataset in Docker, next to the repo when run natively
DEFAULT_DATASET = Path("/app/dataset") if Path("/app/dataset").exists() else ROOT.parent / "dataset_ujednolicony"
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


@dataclass
class Config:
    # devices
    detector_device: str = "GPU"
    appearance_device: str = "GPU"
    # detection
    detector_model: str = "models/yolo26s_openvino_model"
    imgsz: int = 640
    det_conf: float = 0.2
    vehicle_classes: tuple = (2, 3, 5, 7)
    detect_every_n: int = 1
    # ROI
    roof_fraction: float = 0.45
    roof_expand_up: float = 0.15
    box_smooth: float = 1.0
    # photometry
    baseline_window: int = 20
    bright_k: float = 1.10
    sat_min: int = 80
    val_min: int = 100
    blown_v: int = 250
    blown_s: int = 40
    ring_px: int = 3
    red_h: list = field(default_factory=lambda: [[0, 8], [165, 179]])
    amber_h: list = field(default_factory=lambda: [[10, 30]])
    blue_h: list = field(default_factory=lambda: [[95, 130]])
    min_blob_cells: int = 4
    min_coherence: float = 0.80
    rel_amp_min: float = 0.45
    presence_min: float = 0.004
    # temporal cascade (frames at 30 FPS)
    t1_window: int = 4
    t2_window: int = 12
    t3_window: int = 45
    t1_edge_min: float = 1.8
    freq_band_hz: tuple = (0.8, 6.0)
    duty_range: tuple = (0.10, 0.90)
    min_periodicity: float = 0.30
    # decision
    attack_frames: int = 2
    attack_score: float = 0.60
    release_frames: int = 10
    release_score: float = 0.35
    provisional: bool = False
    type_mode: str = "gate"
    prior_cap: float = 0.15
    type_min_conf: float = 0.35
    civilian_veto_conf: float = 0.65
    min_track_age: int = 3
    rel_width: tuple = (0.12, 0.98)
    aspect: tuple = (1.5, 12.0)
    strict_without_type: bool = True
    # embedder (path A)
    type_backend: str = "auto"
    type_every_n: int = 10
    type_history: int = 8
    type_recency: float = 0.8
    clip_model: str = "models/clip_vision_ov/model.xml"
    clip_text: str = "models/clip_text_embeds.npz"
    dinov2_model: str = "models/dinov2_small_ov/model.xml"
    classifier_path: str = "models/type_classifier.pkl"
    # output
    draw_all_vehicles: bool = True
    debug: bool = False
    source: str = ""


# YAML key path -> Config attribute
MAPPING = {
    ("devices", "detector"): "detector_device",
    ("devices", "embedder"): "appearance_device",
    ("detector", "model_ir"): "detector_model",
    ("detector", "imgsz"): "imgsz",
    ("detector", "conf"): "det_conf",
    ("detector", "classes"): "vehicle_classes",
    ("detector", "every_n_frames"): "detect_every_n",
    ("roi", "roof_top_pct"): "roof_fraction",
    ("roi", "roof_expand_up"): "roof_expand_up",
    ("photometry", "baseline_window"): "baseline_window",
    ("photometry", "bright_k"): "bright_k",
    ("photometry", "sat_min"): "sat_min",
    ("photometry", "val_min"): "val_min",
    ("photometry", "blown_v"): "blown_v",
    ("photometry", "blown_s"): "blown_s",
    ("photometry", "ring_px"): "ring_px",
    ("photometry", "hue", "red"): "red_h",
    ("photometry", "hue", "amber"): "amber_h",
    ("photometry", "hue", "blue"): "blue_h",
    ("photometry", "min_blob_cells"): "min_blob_cells",
    ("photometry", "min_coherence"): "min_coherence",
    ("photometry", "min_amplitude"): "rel_amp_min",
    ("temporal", "t1_window"): "t1_window",
    ("temporal", "t2_window"): "t2_window",
    ("temporal", "t3_window"): "t3_window",
    ("temporal", "t1_edge_min"): "t1_edge_min",
    ("temporal", "freq_band_hz"): "freq_band_hz",
    ("temporal", "duty_range"): "duty_range",
    ("temporal", "min_periodicity"): "min_periodicity",
    ("decision", "attack_frames"): "attack_frames",
    ("decision", "attack_score"): "attack_score",
    ("decision", "release_frames"): "release_frames",
    ("decision", "release_score"): "release_score",
    ("decision", "provisional"): "provisional",
    ("decision", "type_mode"): "type_mode",
    ("decision", "prior_cap"): "prior_cap",
    ("decision", "type_min_conf"): "type_min_conf",
    ("decision", "civilian_veto_conf"): "civilian_veto_conf",
    ("decision", "gates", "min_track_age"): "min_track_age",
    ("decision", "gates", "rel_width"): "rel_width",
    ("decision", "gates", "aspect"): "aspect",
    ("embedder", "impl"): "type_backend",
    ("embedder", "every_n_frames"): "type_every_n",
    ("embedder", "history"): "type_history",
    ("embedder", "recency"): "type_recency",
    ("output", "draw_all_vehicles"): "draw_all_vehicles",
}


def _flatten(d: dict, prefix=()):
    for k, v in d.items():
        key = prefix + (k,)
        if isinstance(v, dict) and key not in MAPPING:
            yield from _flatten(v, key)
        else:
            yield key, v


def load_config(path: str | Path | None = None) -> Config:
    """Defaults overridden by the YAML file (configs/default.yaml when no path is given)."""
    cfg = Config()
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.exists():
        if path:
            raise FileNotFoundError(f"Config not found: {p}")
        return cfg
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    for key, value in _flatten(data):
        attr = MAPPING.get(key)
        if attr is None:
            print(f"[config] unknown key ignored: {'.'.join(key)}")
            continue
        if isinstance(value, list) and attr in ("vehicle_classes", "freq_band_hz", "duty_range", "rel_width", "aspect"):
            value = tuple(value)
        setattr(cfg, attr, value)
    cfg.source = str(p)
    return cfg
