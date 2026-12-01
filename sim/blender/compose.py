"""Compose linear EXR light passes into H.264 MP4 clips and CARLA-format JSONL labels.

Takes a pass directory rendered by ``sim/blender/render_passes.py`` containing
``meta.json``, ``base/NNNN.exr`` and ``g0..g3/NNNN.exr``, synthesises any flash
pattern (including LED PWM and global or rolling shutter via
:func:`sim.blender.patterns.sample_exposure`), adds glare/bloom, tone-maps to
sRGB and writes ``<clip_id>.mp4`` plus ``<clip_id>.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from sim.blender.patterns import COLOURS, GROUPS, Camera, make_pattern, sample_exposure


def _read_exr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise FileNotFoundError(path)
    return img[..., :3].astype(np.float32)  # BGR linear


def _tonemap_srgb(linear_bgr: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    x = np.maximum(0.0, linear_bgr * exposure)
    # Soft bloom on saturated beacon highlights
    bright = np.maximum(0.0, x - 1.2)
    if float(bright.max()) > 0.0:
        bloom = cv2.GaussianBlur(bright, (0, 0), sigmaX=6.0) + 0.4 * cv2.GaussianBlur(bright, (0, 0), sigmaX=18.0)
        x = x + 0.35 * bloom
    # ACES-like filmic curve + sRGB gamma
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    srgb = np.clip(mapped, 0.0, 1.0) ** (1.0 / 2.2)
    return (srgb * 255.0 + 0.5).astype(np.uint8)


def compose_sequence(
    pass_dir: Path,
    out_mp4: Path,
    pattern_name: str,
    seed: int = 0,
    gain: float = 1.6,
    rolling_shutter_ms: float = 0.0,
    pwm_hz: float = 400.0,
) -> dict:
    """Compose one MP4 + JSONL clip from linear passes in ``pass_dir``."""
    meta = json.loads((pass_dir / "meta.json").read_text(encoding="utf-8"))
    fps = float(meta.get("fps", 30.0))
    n_frames = int(meta["frames"])
    rng = np.random.default_rng(seed)
    pat = make_pattern(pattern_name, rng)
    cam = Camera(
        exposure_s=float(rng.uniform(1 / 500, 1 / 120)),
        readout_s=rolling_shutter_ms / 1000.0,
        pwm_hz=pwm_hz,
        pwm_duty=float(rng.uniform(0.35, 0.75)),
        pwm_phase=float(rng.uniform(0.0, 1.0)),
    )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".raw.mp4")
    writer = None
    jsonl_lines = []

    for fi in range(n_frames):
        base = _read_exr(pass_dir / "base" / f"{fi:04d}.exr")
        h, w = base.shape[:2]
        if writer is None:
            writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        t_s = fi / fps
        drives = sample_exposure(pat, cam, t_s, rows=h)
        acc = base.copy()
        max_drv = 0.0
        for g in GROUPS:
            drv = drives[g].astype(np.float32)
            max_drv = max(max_drv, float(drv.max()))
            if float(drv.max()) <= 1e-4:
                continue
            g_img = _read_exr(pass_dir / g / f"{fi:04d}.exr")
            r_c, g_c, b_c = COLOURS[pat.colours[g]]
            bgr_tint = np.array([b_c, g_c, r_c], dtype=np.float32) * gain
            acc += g_img * drv[:, None, None] * bgr_tint[None, None, :]
        frame_u8 = _tonemap_srgb(acc)
        writer.write(frame_u8)

        fmeta = meta["per_frame"][fi] if "per_frame" in meta and fi < len(meta["per_frame"]) else {"objects": []}
        objs = []
        for ob in fmeta.get("objects", []):
            ob_copy = dict(ob)
            if ob_copy.get("is_ev", ob_copy.get("class") != "vehicle"):
                ob_copy["lights_active"] = bool(pat.emergency)
                ob_copy["warning_light"] = bool(pat.warning_light)
                ob_copy["lamp_state"] = "on" if max_drv > 0.15 else "off"
            objs.append(ob_copy)
        jsonl_lines.append(json.dumps({"frame": fi, "timestamp_s": round(t_s, 6), "objects": objs}))

    if writer is not None:
        writer.release()
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_mp4), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4)],
        check=True,
    )
    tmp_mp4.unlink(missing_ok=True)
    out_mp4.with_suffix(".jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    return {"mp4": str(out_mp4), "frames": n_frames, "pattern": pattern_name, "emergency": pat.emergency}


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--passes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pattern", default="pl_blue_alternate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rolling-shutter-ms", type=float, default=0.0)
    args = ap.parse_args()
    print(json.dumps(compose_sequence(args.passes, args.out, args.pattern, args.seed, rolling_shutter_ms=args.rolling_shutter_ms)))


if __name__ == "__main__":
    main()
