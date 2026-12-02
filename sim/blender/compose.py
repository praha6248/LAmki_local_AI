"""Compose linear light passes into dashcam MP4 clips with CARLA-format labels.

Input: pass directories rendered by ``sim/blender/render_passes.py``
(``meta.json``, ``base/NNNN.hdr`` and ``g0..g3/NNNN.hdr``, linear Radiance RGBE).
Light transport is linear, so a frame with any beacon colour / drive is::

    linear = base + sum_g gain * colour_g * drive_g(row) * pass_g

``drive_g(row)`` comes from :func:`sim.blender.patterns.sample_exposure`: the flash
pattern is multiplied by the LED PWM carrier and integrated over the exposure
window of each pixel row (global shutter: one window per frame; rolling
shutter: windows shifted by ``readout * row / height``). Then the compositor
adds optional haze, a multi-scale bloom of the over-exposed energy, a filmic
tone curve, sensor noise, and writes an MPEG-4 clip with OpenCV.

Every pass directory gives several clips with identical geometry: an
emergency pattern with a global shutter, another with a rolling shutter and
short exposure (PWM banding), the same vehicle with its lights off and, for
every third sequence, an amber / indicator negative or a lights-switching-on
clip. Matched on/off pairs are the point: they differ only in the flicker.

Outputs follow ``dataset_syntetyczny/carla_500``: per clip ``<id>.mp4``,
``<id>.json`` (clip metadata) and ``<id>.jsonl`` (one line per frame with
``objects``; the emergency vehicle carries ``cls`` in ``karetki`` /
``policja`` / ``straz_pozarna``, ``emergency``, ``lights_active``,
``lamp_state`` and the visible ``lamps``), plus a ``manifest.csv`` with the
CARLA columns and a few extra ones (``pattern``, ``rolling_shutter_ms`` ...).

Usage::

    python -m sim.blender.compose --passes ../dataset_syntetyczny/blender_v1/_passes \
        --out ../dataset_syntetyczny/blender_v1 [--workers 3]
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from sim.blender.patterns import COLOURS, EMERGENCY_PATTERNS, GROUPS, Camera, Pattern, make_pattern, sample_exposure

MANIFEST_COLUMNS = ["id", "split", "weather", "map", "scenario", "vehicle", "ev_lights", "coverage_group", "mp4",
                    "frame_annotations", "yolo_frames", "lamp_reliable", "pattern", "rolling_shutter_ms",
                    "exposure_ms", "pwm_hz", "seq"]
NIGHT_TODS = ("night", "night_wet", "dusk")


def read_hdr(path: Path) -> np.ndarray:
    """Linear float32 BGR image of a Radiance ``.hdr`` pass."""
    img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float32)


def split_of(seed: int) -> str:
    """Deterministic split by sequence seed (whole sequences stay in one split)."""
    return {0: "test", 1: "valid"}.get(seed % 5, "train")


def plan_variants(meta: dict, seed: int) -> list[dict]:
    """Clip variants of one pass sequence (pattern, sensor timing, look)."""
    rng = np.random.default_rng(seed * 7919 + 11)
    night = meta["tod"] in NIGHT_TODS
    em = list(EMERGENCY_PATTERNS)
    a, b = rng.choice(em, size=2, replace=False)

    def look(rs: bool) -> dict:
        if rs:      # short exposure + rolling shutter: PWM banding across the lamp rows
            exposure = rng.uniform(1 / 4000, 1 / 800) if not night else rng.uniform(1 / 1000, 1 / 250)
            readout = rng.uniform(0.012, 0.030)
        else:
            exposure = rng.uniform(1 / 1000, 1 / 200) if not night else rng.uniform(1 / 60, 1 / 30)
            readout = 0.0
        return {"exposure_s": float(exposure), "readout_s": float(readout), "pwm_hz": float(rng.choice([0, 200, 400, 600, 1000])),
                "pwm_duty": float(rng.uniform(0.35, 0.8)), "pwm_phase": float(rng.uniform(0, 1)),
                "lamp_gain": float(rng.uniform(0.25, 0.9) if night else rng.uniform(2.0, 6.0)),
                "haze": float(rng.choice([0.0, 0.0, 0.0, rng.uniform(0.08, 0.3)])),
                "noise": float(rng.uniform(1.0, 2.5) if not night else rng.uniform(2.0, 5.0)),
                "bloom": float(rng.uniform(0.15, 0.4) if not night else rng.uniform(0.3, 0.8)),
                "pattern_seed": int(rng.integers(1 << 30))}

    look_a = look(False)
    # The lights-off twin shares every look parameter (exposure, haze, bloom, noise seed) with
    # variant "a", so the pair differs only in the lamp passes and not in global tone.
    out = [dict(tag="a", pattern=str(a), **look_a), dict(tag="b", pattern=str(b), **look(True)),
           dict(tag="off", pattern="off", **look_a)]
    if seed % 3 == 0:
        kind = ["amber_warning", "hazards", rng.choice(["turn_left", "turn_right"]), "switch_on"][(seed // 3) % 4]
        if kind == "switch_on":
            out.append(dict(tag="sw", pattern=str(rng.choice(em)), switch_on_s=float(rng.uniform(1.5, 3.0)), **look(False)))
        else:
            out.append(dict(tag="neg", pattern=str(kind), **look(False)))
    return out


def tonemap(x: np.ndarray, bloom: float, rng: np.random.Generator, noise: float) -> np.ndarray:
    """Bloom of the over-exposed energy, filmic curve, gamma and sensor noise -> uint8 BGR."""
    bright = np.maximum(x - 1.0, 0.0)
    if bloom > 0 and float(bright.max()) > 0:
        glow = (0.5 * cv2.GaussianBlur(bright, (0, 0), 2.5) + 0.3 * cv2.GaussianBlur(bright, (0, 0), 9)
                + 0.2 * cv2.GaussianBlur(bright, (0, 0), 28))
        x = x + bloom * glow
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    srgb = np.clip(mapped, 0, 1) ** (1 / 2.2) * 255
    srgb += rng.normal(0, noise, srgb.shape[:2])[..., None] + rng.normal(0, noise * 0.5, srgb.shape)
    return np.clip(srgb + 0.5, 0, 255).astype(np.uint8)


def coverage(meta: dict, variant: dict) -> tuple[str, str]:
    """``(ev_lights, coverage_group)`` manifest values of a variant."""
    if "switch_on_s" in variant:
        return "switch_on", "switch_on"
    if variant["pattern"] in EMERGENCY_PATTERNS:
        return "on", "active" if variant["readout_s"] == 0 else "active_rolling_shutter"
    sp = meta.get("scenario_params", {})
    parked = meta["scenario"] == "parked" or (meta["scenario"] == "follow" and sp.get("ego_speed", 1) == 0
                                               and abs(sp.get("d1", 0) - sp.get("d0", 0)) < 1.0)
    if variant["pattern"] == "off":
        return "off", "off_parked" if parked else "off_driving"
    return "off", f"off_{variant['pattern']}"


def compose_sequence(pass_dir: Path, out_root: Path) -> list[dict]:
    """Write all clip variants of one pass directory; return their manifest rows."""
    meta = json.loads((pass_dir / "meta.json").read_text())
    seed = int(meta["seed"])
    split = split_of(seed)
    fps = float(meta["fps"])
    n = int(meta["frames"])
    w, h = meta["size"]
    variants = plan_variants(meta, seed)
    rows, writers, jsonl, states = [], [], [], []
    for v in variants:
        pat: Pattern = make_pattern(v["pattern"], np.random.default_rng(v["pattern_seed"]))
        cam = Camera(exposure_s=v["exposure_s"], readout_s=v["readout_s"], pwm_hz=v["pwm_hz"], pwm_duty=v["pwm_duty"],
                     pwm_phase=v["pwm_phase"])
        ev_lights, group = coverage(meta, v)
        folder = {"on": "swiatla_wlaczone", "off": "swiatla_wylaczone", "switch_on": "swiatla_przelaczane"}[ev_lights]
        rel = Path(split) / folder / meta["tod"]
        cid = f"blender_{seed:04d}_{v['tag']}"
        (out_root / rel).mkdir(parents=True, exist_ok=True)
        writers.append(cv2.VideoWriter(str(out_root / rel / f"{cid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)))
        jsonl.append([])
        states.append((pat, cam, v, np.random.default_rng(v["pattern_seed"] + 1)))
        clip_meta = {"id": cid, "split": split, "seq": pass_dir.name, "source": "blender", "variant": v,
                     "pattern": {"name": pat.name, "params": pat.params, "colours": pat.colours,
                                 "emergency": pat.emergency, "warning_light": pat.warning_light},
                     "ev_lights": ev_lights, "coverage_group": group, "scene": {k: meta[k] for k in meta if k != "per_frame"}}
        (out_root / rel / f"{cid}.json").write_text(json.dumps(clip_meta, indent=1))
        rows.append({"id": cid, "split": split, "weather": meta["tod"], "map": "blender_street", "scenario": meta["scenario"],
                     "vehicle": f"blender.{meta['vehicle']}", "ev_lights": ev_lights, "coverage_group": group,
                     "mp4": str(rel / f"{cid}.mp4"), "frame_annotations": str(rel / f"{cid}.jsonl"), "yolo_frames": 0,
                     "lamp_reliable": True, "pattern": pat.name, "rolling_shutter_ms": round(v["readout_s"] * 1000, 2),
                     "exposure_ms": round(v["exposure_s"] * 1000, 3), "pwm_hz": v["pwm_hz"], "seq": pass_dir.name})
    for fi in range(n):
        base = read_hdr(pass_dir / "base" / f"{fi:04d}.hdr")
        passes = {g: read_hdr(pass_dir / g / f"{fi:04d}.hdr") for g in GROUPS}
        lum = base.mean(axis=2)
        scale = float(np.clip(0.3 / max(np.percentile(lum, 70), 1e-4), 0.5, 40.0))
        t = fi / fps
        fmeta = meta["per_frame"][fi]
        for k, (pat, cam, v, rng) in enumerate(states):
            active = pat.emergency and t >= v.get("switch_on_s", 0.0)
            drives = sample_exposure(pat, cam, t, rows=h) if (pat.name != "off" and (active or not pat.emergency)) else None
            x = base.copy()
            mean_drive = {g: 0.0 for g in GROUPS}
            if drives is not None:
                for g in GROUPS:
                    d = drives[g].astype(np.float32)
                    mean_drive[g] = float(d.mean())
                    if float(d.max()) < 1e-4:
                        continue
                    r, gg, b = COLOURS[pat.colours[g]]
                    x += passes[g] * (d[:, None, None] * v["lamp_gain"]) * np.array([b, gg, r], np.float32)
            x *= scale
            if v["haze"] > 0:
                x = x * (1 - v["haze"]) + v["haze"] * np.array([0.62, 0.6, 0.58], np.float32) * 0.6
            writers[k].write(tonemap(x, v["bloom"], rng, v["noise"]))
            objs = []
            for o in fmeta["objects"]:
                oo = {key: o[key] for key in ("cls", "track_id", "xyxy_norm", "pixels", "truncated")}
                if o.get("emergency"):
                    oo["lamps"] = [{"part": lp["part"], "group": lp["group"], "xyxy_norm": lp["xyxy_norm"],
                                    "lights_active": bool(active), "emitting": mean_drive[lp["group"]] > 0.15}
                                   for lp in o.get("lamps", [])]
                    oo.update(emergency=True, lights_active=bool(active), warning_light=bool(pat.warning_light),
                              lamp_state="on" if active else ("warning" if pat.warning_light else "off"),
                              lamp_state_source="render")
                objs.append(oo)
            jsonl[k].append(json.dumps({"id": rows[k]["id"], "mp4": Path(rows[k]["mp4"]).name, "timestamp_s": round(t, 4),
                                        "quality": "synthetic_blender", "objects": objs}))
    for k, wr in enumerate(writers):
        wr.release()
        (out_root / rows[k]["frame_annotations"]).write_text("\n".join(jsonl[k]) + "\n")
    print(f"{pass_dir.name}: {len(rows)} clips", flush=True)
    return rows


def main() -> None:
    """Compose every pass directory under ``--passes`` and write ``manifest.csv``."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--passes", type=Path, required=True, help="directory with seq_NNNN pass directories")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=[], help="sequence directory names to compose")
    args = ap.parse_args()
    dirs = sorted(d for d in args.passes.glob("seq_*") if (d / "meta.json").exists() and (not args.only or d.name in args.only))
    manifest = args.out / "manifest.csv"
    old = []
    if manifest.exists():
        with open(manifest, newline="") as fh:
            old = [r for r in csv.DictReader(fh) if r["seq"] not in {d.name for d in dirs}]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for rs in ex.map(compose_sequence, dirs, [args.out] * len(dirs)) for r in rs]
    with open(manifest, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        wr.writeheader()
        for r in sorted(old + rows, key=lambda r: r["id"]):
            wr.writerow(r)
    print(f"{len(rows)} clips composed, manifest {manifest}")


if __name__ == "__main__":
    main()
