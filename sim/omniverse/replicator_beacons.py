"""Omniverse / Isaac Sim Replicator generator for OpenUSD emergency vehicles (item e1).

Loads the OpenUSD vehicle assets exported by ``sim/blender/export_usd.py``,
places emergency and civilian vehicles on a procedural road with randomised
time-of-day / wet-asphalt reflections, drives the ``g0..g3`` beacon prims per
frame via :mod:`sim.blender.patterns`, and writes H.264 ``.mp4`` clips +
CARLA-compatible ``.jsonl`` frame annotations + ``manifest.csv``.

Run with the local Isaac Sim environment::

    OMNI_KIT_ACCEPT_EULA=YES /home/natalia/Desktop/omniverse/env_isaaclab/bin/python \
        sim/omniverse/replicator_beacons.py \
        --assets ../dataset_syntetyczny/omniverse_v1/assets_usd \
        --out ../dataset_syntetyczny/omniverse_v1 --clips 20
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.blender.patterns import (  # noqa: E402
    COLOURS,
    EMERGENCY_PATTERNS,
    GROUPS,
    NEGATIVE_PATTERNS,
    Camera,
    make_pattern,
    sample_exposure,
)


def project_bbox_norm(corners_world: np.ndarray, view_proj: np.ndarray) -> list[float] | None:
    """Project ``(N, 3)`` world points through a ``4x4`` row-vector ``view_proj`` matrix to ``xyxy_norm``."""
    ones = np.ones((len(corners_world), 1), dtype=np.float64)
    clip = np.hstack([corners_world, ones]) @ view_proj
    valid = clip[:, 3] > 0.05
    if not np.any(valid):
        return None
    ndc = clip[valid, :3] / clip[valid, 3:4]
    xs = 0.5 * (ndc[:, 0] + 1.0)
    ys = 0.5 * (1.0 - ndc[:, 1])
    x0, y0 = float(np.clip(xs.min(), 0.0, 1.0)), float(np.clip(ys.min(), 0.0, 1.0))
    x1, y1 = float(np.clip(xs.max(), 0.0, 1.0)), float(np.clip(ys.max(), 0.0, 1.0))
    if x1 - x0 < 1e-3 or y1 - y0 < 1e-3:
        return None
    return [round(x0, 6), round(y0, 6), round(x1, 6), round(y1, 6)]


def bbox_corners(bbox_xyz: list[float], pos: tuple[float, float, float], yaw_rad: float = 0.0) -> np.ndarray:
    """Transform an axis-aligned local ``[x0,y0,z0,x1,y1,z1]`` box by yaw + translation."""
    x0, y0, z0, x1, y1, z1 = bbox_xyz
    pts = np.array(
        [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)],
        dtype=np.float64,
    )
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return pts @ rot + np.asarray(pos, dtype=np.float64)


def run_replicator(args: argparse.Namespace) -> None:
    """Launch headless Kit / Isaac Sim, render clips and write CARLA-format annotations."""
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp  # type: ignore[import-not-found]

    sim_app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})
    try:
        import cv2
        import omni.replicator.core as rep  # type: ignore[import-not-found]
        import omni.usd  # type: ignore[import-not-found]
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade  # type: ignore[import-not-found]

        asset_manifest = json.loads((args.assets / "asset_manifest.json").read_text(encoding="utf-8"))
        ev_kinds = [k for k, v in asset_manifest.items() if v["is_emergency"]]
        w, h = (int(x) for x in args.res.split("x"))
        args.out.mkdir(parents=True, exist_ok=True)
        manifest_rows = []

        for clip_idx in range(args.clips):
            rng = np.random.default_rng(args.seed + clip_idx)
            split = "train" if clip_idx % 5 < 3 else ("valid" if clip_idx % 5 == 3 else "test")
            kind = ev_kinds[clip_idx % len(ev_kinds)]
            ameta = asset_manifest[kind]
            is_on = (clip_idx % 2 == 0)
            pat_name = str(rng.choice(EMERGENCY_PATTERNS if is_on else NEGATIVE_PATTERNS))
            pat = make_pattern(pat_name, rng)
            weather = str(rng.choice(["dzien_slonecznie", "noc", "noc_deszcz", "zmierzch"]))
            night = "noc" in weather or weather == "zmierzch"
            wet = "deszcz" in weather

            ctx = omni.usd.get_context()
            ctx.new_stage()
            stage = ctx.get_stage()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

            # Ground road plane
            road = UsdGeom.Cube.Define(stage, "/World/Road")
            road.CreateSizeAttr(1.0)
            UsdGeom.XformCommonAPI(road).SetScale(Gf.Vec3f(400.0, 12.0, 0.05))
            UsdGeom.XformCommonAPI(road).SetTranslate(Gf.Vec3d(80.0, 0.0, -0.025))
            mat_road = UsdShade.Material.Define(stage, "/World/Looks/RoadMat")
            sh_road = UsdShade.Shader.Define(stage, "/World/Looks/RoadMat/Shader")
            sh_road.CreateIdAttr("UsdPreviewSurface")
            sh_road.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.05, 0.05, 0.055))
            sh_road.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.14 if wet else 0.82)
            mat_road.CreateSurfaceOutput().ConnectToSource(sh_road.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI(road).Bind(mat_road)

            # Ambient dome + distant light
            dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
            dome.CreateIntensityAttr(60.0 if night else 900.0)
            sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
            sun.CreateIntensityAttr(40.0 if night else 2200.0)

            # Reference exported OpenUSD emergency vehicle
            ev_prim = stage.DefinePrim("/World/EV", "Xform")
            ev_prim.GetReferences().AddReference(str((args.assets / ameta["usd_file"]).resolve()))
            ev_xf = UsdGeom.XformCommonAPI(ev_prim)

            # Create controllable sphere lights + emissive overrides per group g0..g3
            group_lights: dict[str, list] = {g: [] for g in GROUPS}
            for g, units in ameta["lamp_groups"].items():
                for ui, u in enumerate(units):
                    bx = u["bbox_xyz"]
                    cx, cy, cz = 0.5 * (bx[0] + bx[3]), 0.5 * (bx[1] + bx[4]), 0.5 * (bx[2] + bx[5])
                    sl = UsdLux.SphereLight.Define(stage, f"/World/EV/OmniBeacon_{g}_{ui}")
                    sl.CreateRadiusAttr(0.07)
                    sl.CreateIntensityAttr(0.0)
                    UsdGeom.XformCommonAPI(sl).SetTranslate(Gf.Vec3d(cx, cy, cz))
                    group_lights[g].append(sl)

            cam_prim = UsdGeom.Camera.Define(stage, "/World/DashCam")
            cam_prim.CreateFocalLengthAttr(24.0)
            cam_xf = UsdGeom.XformCommonAPI(cam_prim)
            cam_xf.SetTranslate(Gf.Vec3d(0.0, 0.0, 1.35))
            # Look along +X (+Z up): rotate -90 deg around Z then +90 deg around X -> standard USD -Z camera looks +X
            cam_xf.SetRotate(Gf.Vec3f(90.0, 0.0, -90.0))

            rp = rep.create.render_product("/World/DashCam", (w, h))
            rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb_annot.attach([rp])

            clip_id = f"omni_{split}_{clip_idx:05d}"
            rel_dir = Path(split) / ("swiatla_wlaczone" if pat.emergency else "swiatla_wylaczone") / weather
            out_dir = args.out / rel_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            mp4_path = out_dir / f"{clip_id}.mp4"
            tmp_mp4 = out_dir / f"{clip_id}.raw.mp4"
            writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))

            start_x = float(rng.uniform(14.0, 28.0))
            rel_vx = float(rng.uniform(-3.5, 3.5))
            lane_y = float(rng.choice([-1.8, 0.0, 1.8]))
            yaw = float(rng.uniform(-0.08, 0.08))
            sensor_cam = Camera(exposure_s=1 / 250, readout_s=0.0, pwm_hz=400.0)
            jsonl_lines = []

            for fi in range(args.frames):
                t_s = fi / args.fps
                pos = (max(7.5, start_x + rel_vx * t_s), lane_y, 0.0)
                ev_xf.SetTranslate(Gf.Vec3d(*pos))
                ev_xf.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(yaw)))

                drv = sample_exposure(pat, sensor_cam, t_s, rows=1)
                max_d = 0.0
                for g in GROUPS:
                    level = float(drv[g][0])
                    max_d = max(max_d, level)
                    rc, gc, bc = COLOURS[pat.colours[g]]
                    for sl in group_lights[g]:
                        sl.GetIntensityAttr().Set(level * (45000.0 if night else 120000.0))
                        sl.GetColorAttr().Set(Gf.Vec3f(rc, gc, bc))

                rep.orchestrator.step(rt_subframes=2)
                rgba = rgb_annot.get_data()
                bgr = cv2.cvtColor(np.asarray(rgba)[..., :3], cv2.COLOR_RGB2BGR)
                writer.write(bgr)

                cam_obj = UsdGeom.Camera(cam_prim)
                gf_cam = cam_obj.GetCamera(omni.usd.get_context().get_stage().GetTimeCodesPerSecond() * 0)
                view = np.array(gf_cam.GetFrustum().ComputeViewMatrix(), dtype=np.float64)
                proj = np.array(gf_cam.GetFrustum().ComputeProjectionMatrix(), dtype=np.float64)
                vp = view @ proj
                vbox = project_bbox_norm(bbox_corners(ameta["bbox_xyz"], pos, yaw), vp)
                lamps = []
                for g, units in ameta["lamp_groups"].items():
                    for u in units:
                        lb = project_bbox_norm(bbox_corners(u["bbox_xyz"], pos, yaw), vp)
                        if lb is not None:
                            lamps.append({"group": g, "xyxy_norm": lb})
                objs = []
                if vbox is not None:
                    objs.append({
                        "track_id": 1,
                        "class": ameta["vehicle_class"],
                        "xyxy_norm": vbox,
                        "lights_active": bool(pat.emergency),
                        "warning_light": bool(pat.warning_light),
                        "lamp_state": "on" if max_d > 0.15 else "off",
                        "lamps": lamps,
                    })
                jsonl_lines.append(json.dumps({"frame": fi, "timestamp_s": round(t_s, 6), "objects": objs}))

            writer.release()
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_mp4), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4_path)],
                check=True,
            )
            tmp_mp4.unlink(missing_ok=True)
            jsonl_path = out_dir / f"{clip_id}.jsonl"
            jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
            manifest_rows.append({
                "id": clip_id,
                "split": split,
                "mp4": str(mp4_path.relative_to(args.out)),
                "frame_annotations": str(jsonl_path.relative_to(args.out)),
                "vehicle_kind": kind,
                "klasa": ameta["vehicle_class"],
                "pattern": pat_name,
                "ev_lights": "on" if pat.emergency else "off",
                "coverage_group": "active" if pat.emergency else "off_driving",
                "weather": weather,
                "scenario": "dashcam_follow",
            })
            print(f"[{clip_idx+1}/{args.clips}] wrote {clip_id} ({pat_name}, {weather})", flush=True)

        if manifest_rows:
            with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
                wr.writeheader()
                wr.writerows(manifest_rows)
    finally:
        sim_app.close()


def main() -> None:
    """Parse CLI options and invoke Replicator."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=Path, default=Path("../dataset_syntetyczny/omniverse_v1/assets_usd"))
    ap.add_argument("--out", type=Path, default=Path("../dataset_syntetyczny/omniverse_v1"))
    ap.add_argument("--clips", type=int, default=20)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    run_replicator(args)


if __name__ == "__main__":
    main()
