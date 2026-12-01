"""Omniverse / Isaac Sim Replicator generator for OpenUSD emergency vehicles (item e1).

Loads the OpenUSD vehicle assets exported by ``sim/blender/export_usd.py``,
places emergency and civilian vehicles on a procedural road with randomised
time-of-day / wet-asphalt reflections, drives the ``g0..g3`` beacon prims per
frame via :mod:`sim.blender.patterns`, and writes MPEG-4 ``.mp4`` clips (OpenCV),
CARLA-compatible ``.jsonl`` frame annotations, semantic masks, Replicator 2D
boxes and ``manifest.csv``.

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


MANIFEST_COLUMNS = ["id", "split", "weather", "map", "scenario", "vehicle", "ev_lights", "coverage_group", "mp4",
                    "frame_annotations", "yolo_frames", "lamp_reliable", "pattern", "rolling_shutter_ms",
                    "exposure_ms", "pwm_hz", "seq"]
# Outward offset (m, vehicle frame) of a unit's sphere light by lamp part, so the light is not
# enclosed by the opaque lamp mesh.
LIGHT_OFFSET = {"bar": (0.0, 0.0, 0.14), "rear": (-0.12, 0.0, 0.0), "grille": (0.1, 0.0, 0.0),
                "corner_f": (0.1, 0.0, 0.0), "corner_r": (-0.1, 0.0, 0.0)}
WEATHERS = ("dzien_slonecznie", "dzien_pochmurno", "zmierzch", "noc", "noc_deszcz")


def lamp_part(prim_name: str) -> str:
    """``lamp_g0_corner_f_0`` -> ``corner_f``."""
    return "_".join(prim_name.split("_")[2:-1])


def add_semantic(prim, label: str) -> None:
    """Attach a semantic ``class`` label (UsdSemantics.LabelsAPI, or the legacy Semantics schema)."""
    try:
        from pxr import UsdSemantics  # type: ignore[import-not-found]

        UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr().Set([label])
    except Exception:  # noqa: BLE001 - older Kit builds
        import Semantics  # type: ignore[import-not-found]

        sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set(label)


def run_replicator(args: argparse.Namespace) -> None:
    """Launch headless Kit / Isaac Sim, render clips and write CARLA-format annotations.

    Per clip: a new stage with a road, kerbs, a dome + distant light (randomised
    sun elevation / azimuth, intensity and colour by time of day; wet asphalt in
    rain), the referenced USD emergency vehicle and up to two civilian cars, and a
    dashcam with randomised height, pitch, yaw, focal length and ego / vehicle
    motion. Per frame the beacon drive of every group (``sample_exposure``: pattern
    x LED PWM integrated over the exposure) sets the emissive colour of the group
    material (``/World/EV/_materials/Vehicle_lamp_gK``) and the intensity / colour
    of one sphere light per unit. Outputs: ``<id>.mp4`` (RGB), ``<id>.jsonl``
    (CARLA objects with ``cls``, ``emergency``, ``lights_active``, ``lamps``),
    ``<id>.json``, per-frame semantic masks ``masks/<id>/NNNN.png`` and the
    Replicator tight 2D boxes ``<id>.boxes.jsonl``, plus ``manifest.csv``.
    """
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp  # type: ignore[import-not-found]

    sim_app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})
    try:
        import cv2
        import omni.replicator.core as rep  # type: ignore[import-not-found]
        import omni.usd  # type: ignore[import-not-found]
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade  # type: ignore[import-not-found]

        def preview_material(stage, path: str, colour, rough: float):
            mat = UsdShade.Material.Define(stage, path)
            sh = UsdShade.Shader.Define(stage, path + "/Shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            return mat

        def cube(stage, path: str, scale, trans, mat):
            c = UsdGeom.Cube.Define(stage, path)
            c.CreateSizeAttr(1.0)
            xf = UsdGeom.XformCommonAPI(c)
            xf.SetScale(Gf.Vec3f(*scale))
            xf.SetTranslate(Gf.Vec3d(*trans))
            UsdShade.MaterialBindingAPI(c).Bind(mat)
            return c

        asset_manifest = json.loads((args.assets / "asset_manifest.json").read_text(encoding="utf-8"))
        ev_kinds = [k for k, v in asset_manifest.items() if v["is_emergency"]]
        civ_kinds = [k for k, v in asset_manifest.items() if not v["is_emergency"]]
        w, h = (int(x) for x in args.res.split("x"))
        args.out.mkdir(parents=True, exist_ok=True)
        manifest_rows = []

        for clip_idx in range(args.clips):
            rng = np.random.default_rng(args.seed + clip_idx)
            split = "train" if clip_idx % 5 < 3 else ("valid" if clip_idx % 5 == 3 else "test")
            kind = ev_kinds[clip_idx % len(ev_kinds)]
            ameta = asset_manifest[kind]
            is_on = clip_idx % 2 == 0
            pat_name = str(rng.choice(EMERGENCY_PATTERNS if is_on else NEGATIVE_PATTERNS))
            pat = make_pattern(pat_name, rng)
            weather = str(rng.choice(WEATHERS))
            night = weather.startswith("noc")
            dusk = weather == "zmierzch"
            wet = "deszcz" in weather or (weather == "dzien_pochmurno" and rng.random() < 0.5)
            exposure = float(rng.uniform(1 / 60, 1 / 30) if night else rng.uniform(1 / 1000, 1 / 200))
            sensor_cam = Camera(exposure_s=exposure, readout_s=0.0, pwm_hz=float(rng.choice([0, 200, 400, 600])),
                                pwm_duty=float(rng.uniform(0.35, 0.8)), pwm_phase=float(rng.uniform(0, 1)))

            ctx = omni.usd.get_context()
            ctx.new_stage()
            stage = ctx.get_stage()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            road_m = preview_material(stage, "/World/Looks/Road", (0.05, 0.05, 0.055), 0.14 if wet else 0.82)
            kerb_m = preview_material(stage, "/World/Looks/Kerb", (0.33, 0.32, 0.3), 0.3 if wet else 0.9)
            line_m = preview_material(stage, "/World/Looks/Line", (0.8, 0.8, 0.78), 0.6)
            cube(stage, "/World/Road", (400.0, 8.0, 0.05), (80.0, 0.0, -0.025), road_m)
            for side in (1, -1):
                cube(stage, f"/World/Kerb_{'l' if side > 0 else 'r'}", (400.0, 3.0, 0.15), (80.0, side * 5.5, 0.075), kerb_m)
            for k in range(-5, 60):
                cube(stage, f"/World/Dash_{k + 5}", (2.0, 0.12, 0.006), (k * 4.0, 0.0, 0.003), line_m)

            dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
            sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
            if night:
                dome.CreateIntensityAttr(float(rng.uniform(20, 80)))
                dome.CreateColorAttr(Gf.Vec3f(0.5, 0.55, 0.8))
                sun.CreateIntensityAttr(0.0)
            elif dusk:
                dome.CreateIntensityAttr(float(rng.uniform(150, 400)))
                dome.CreateColorAttr(Gf.Vec3f(0.9, 0.7, 0.6))
                sun.CreateIntensityAttr(float(rng.uniform(300, 900)))
                sun.CreateColorAttr(Gf.Vec3f(1.0, 0.6, 0.35))
            else:
                dome.CreateIntensityAttr(float(rng.uniform(600, 1300)))
                sun.CreateIntensityAttr(float(rng.uniform(200, 800) if weather == "dzien_pochmurno" else rng.uniform(1500, 3500)))
            sun_elev = float(rng.uniform(3, 10) if dusk else rng.uniform(20, 65))
            UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(90.0 - sun_elev, 0.0, float(rng.uniform(0, 360))))

            ev_prim = stage.DefinePrim("/World/EV", "Xform")
            ev_prim.GetReferences().AddReference(str((args.assets / ameta["usd_file"]).resolve()))
            add_semantic(ev_prim, "emergency_vehicle")
            ev_xf = UsdGeom.XformCommonAPI(ev_prim)
            group_shaders = {}
            for g in GROUPS:
                sh = UsdShade.Shader(stage.GetPrimAtPath(f"/World/EV/_materials/Vehicle_lamp_{g}/Principled_BSDF"))
                group_shaders[g] = sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f) if sh else None
            group_lights: dict[str, list] = {g: [] for g in GROUPS}
            for g, units in ameta["lamp_groups"].items():
                for ui, u in enumerate(units):
                    bx = u["bbox_xyz"]
                    off = LIGHT_OFFSET.get(lamp_part(u["prim_name"]), (0.0, 0.0, 0.0))
                    c = [0.5 * (bx[i] + bx[i + 3]) + off[i] for i in range(3)]
                    sl = UsdLux.SphereLight.Define(stage, f"/World/EV/OmniBeacon_{g}_{ui}")
                    sl.CreateRadiusAttr(0.05)
                    sl.CreateIntensityAttr(0.0)
                    UsdGeom.XformCommonAPI(sl).SetTranslate(Gf.Vec3d(*c))
                    group_lights[g].append(sl)
                    for prim in stage.Traverse():
                        if prim.GetName() == u["prim_name"] and str(prim.GetPath()).startswith("/World/EV"):
                            add_semantic(prim, f"lamp_{g}")

            civs = []
            for ci in range(int(rng.integers(0, 3)) if civ_kinds else 0):
                ck = str(rng.choice(civ_kinds))
                cp = stage.DefinePrim(f"/World/Civ{ci}", "Xform")
                cp.GetReferences().AddReference(str((args.assets / asset_manifest[ck]["usd_file"]).resolve()))
                add_semantic(cp, "vehicle")
                cpos = (float(rng.uniform(15, 60)), 3.9, 0.0)
                cyaw = float(rng.choice([0.0, math.pi]))
                UsdGeom.XformCommonAPI(cp).SetTranslate(Gf.Vec3d(*cpos))
                UsdGeom.XformCommonAPI(cp).SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(cyaw)))
                civs.append((ck, cpos, cyaw))

            cam_prim = UsdGeom.Camera.Define(stage, "/World/DashCam")
            focal = float(rng.uniform(9.0, 16.0))          # 20.955 mm aperture -> ~66-98 deg horizontal FOV
            cam_prim.CreateFocalLengthAttr(focal)
            cam_prim.CreateHorizontalApertureAttr(20.955)
            cam_prim.CreateVerticalApertureAttr(20.955 * h / w)   # match the render product aspect
            cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
            cam_xf = UsdGeom.XformCommonAPI(cam_prim)
            cam_h = float(rng.uniform(1.2, 1.5))
            pitch, yaw_c = float(rng.uniform(-3, 2)), float(rng.uniform(-5, 5))

            rp = rep.create.render_product("/World/DashCam", (w, h))
            rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb_annot.attach([rp])
            extra = {}
            for name in ("bounding_box_2d_tight", "semantic_segmentation"):
                try:
                    an = rep.AnnotatorRegistry.get_annotator(name, init_params={"colorize": False} if name == "semantic_segmentation" else None)
                    an.attach([rp])
                    extra[name] = an
                except Exception as exc:  # noqa: BLE001
                    print(f"annotator {name} unavailable: {exc}", flush=True)

            clip_id = f"omni_{split}_{clip_idx:05d}"
            folder = "swiatla_wlaczone" if pat.emergency else "swiatla_wylaczone"
            rel_dir = Path(split) / folder / weather
            out_dir = args.out / rel_dir
            (out_dir / "masks" / clip_id).mkdir(parents=True, exist_ok=True)
            mp4_path = out_dir / f"{clip_id}.mp4"
            writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))

            scenario = str(rng.choice(["follow", "oncoming", "parked"]))
            ego_v = float(rng.choice([0.0, rng.uniform(2, 10)]))
            start_d = float(rng.uniform(8, 25))
            if scenario == "follow":
                lane_y, ev_yaw, rel_v = -1.75 + float(rng.choice([0.0, 3.5])), 0.0, float(rng.uniform(-2, 2))
            elif scenario == "oncoming":
                lane_y, ev_yaw, rel_v = 1.75, math.pi, -float(rng.uniform(3, 8))
                start_d = float(rng.uniform(35, 50))
            else:
                lane_y, ev_yaw, rel_v = -3.1, float(rng.choice([0.0, math.pi])), -ego_v
            jsonl_lines, box_lines = [], []
            for _ in range(3):                                  # warm-up: let the RTX accumulation settle
                rep.orchestrator.step(rt_subframes=2)

            for fi in range(args.frames):
                t_s = fi / args.fps
                ego_x = ego_v * t_s
                cam_xf.SetTranslate(Gf.Vec3d(ego_x, -1.75, cam_h))
                # USD cameras look along -Z: rotate X by 90 (look along +Y), then Z by -90 (look along +X).
                cam_xf.SetRotate(Gf.Vec3f(90.0 + pitch, 0.0, -90.0 + yaw_c))
                d = max(6.0, start_d + rel_v * t_s) if scenario != "parked" else max(5.0, start_d + rel_v * t_s)
                pos = (ego_x + d + 0.5 * (ameta["bbox_xyz"][3] - ameta["bbox_xyz"][0]), lane_y, 0.0)
                ev_xf.SetTranslate(Gf.Vec3d(*pos))
                ev_xf.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(ev_yaw)))

                drv = sample_exposure(pat, sensor_cam, t_s, rows=1)
                levels = {g: float(drv[g][0]) for g in GROUPS}
                for g in GROUPS:
                    rc, gc, bc = COLOURS[pat.colours[g]]
                    if group_shaders[g] is not None:
                        k = levels[g] * (40.0 if night else 120.0)
                        group_shaders[g].Set(Gf.Vec3f(rc * k, gc * k, bc * k))
                    for sl in group_lights[g]:
                        sl.GetIntensityAttr().Set(levels[g] * (45000.0 if night else 120000.0))
                        sl.GetColorAttr().Set(Gf.Vec3f(rc, gc, bc))

                rep.orchestrator.step(rt_subframes=4 if night else 2)
                rgba = np.asarray(rgb_annot.get_data())
                if rgba.ndim != 3:
                    rgba = np.zeros((h, w, 4), np.uint8)
                writer.write(cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2BGR))
                if "semantic_segmentation" in extra:
                    try:
                        seg = extra["semantic_segmentation"].get_data()
                        cv2.imwrite(str(out_dir / "masks" / clip_id / f"{fi:04d}.png"), np.asarray(seg["data"]).astype(np.uint16))
                        if fi == 0:
                            (out_dir / "masks" / clip_id / "labels.json").write_text(json.dumps(seg["info"], default=str))
                    except Exception as exc:  # noqa: BLE001
                        print(f"mask frame {fi}: {exc}", flush=True)
                if "bounding_box_2d_tight" in extra:
                    try:
                        bb = extra["bounding_box_2d_tight"].get_data()
                        box_lines.append(json.dumps({"frame": fi, "boxes": np.asarray(bb["data"]).tolist(),
                                                     "info": bb.get("info", {})}, default=str))
                    except Exception as exc:  # noqa: BLE001
                        print(f"boxes frame {fi}: {exc}", flush=True)

                gf_cam = UsdGeom.Camera(cam_prim).GetCamera()
                vp = np.array(gf_cam.frustum.ComputeViewMatrix(), dtype=np.float64) @ np.array(
                    gf_cam.frustum.ComputeProjectionMatrix(), dtype=np.float64)
                vbox = project_bbox_norm(bbox_corners(ameta["bbox_xyz"], pos, ev_yaw), vp)
                active = bool(pat.emergency)
                objs = []
                if vbox is not None:
                    lamps = []
                    for g, units in ameta["lamp_groups"].items():
                        for u in units:
                            lb = project_bbox_norm(bbox_corners(u["bbox_xyz"], pos, ev_yaw), vp)
                            if lb is not None:     # no occlusion test here (see masks for visibility)
                                lamps.append({"part": lamp_part(u["prim_name"]), "group": g, "xyxy_norm": lb,
                                              "lights_active": active, "emitting": levels[g] > 0.15})
                    objs.append({"cls": ameta["vehicle_class"], "track_id": 1, "xyxy_norm": vbox,
                                 "pixels": int((vbox[2] - vbox[0]) * w * (vbox[3] - vbox[1]) * h * 0.8),
                                 "truncated": bool(min(vbox) <= 0.0 or max(vbox) >= 1.0), "emergency": True,
                                 "lights_active": active, "warning_light": bool(pat.warning_light),
                                 "lamp_state": "on" if active else ("warning" if pat.warning_light else "off"),
                                 "lamp_state_source": "render", "lamps": lamps})
                for ci, (ck, cpos, cyaw) in enumerate(civs):
                    cb = project_bbox_norm(bbox_corners(asset_manifest[ck]["bbox_xyz"], cpos, cyaw), vp)
                    if cb is not None:
                        objs.append({"cls": "vehicle", "track_id": 100 + ci, "xyxy_norm": cb,
                                     "pixels": int((cb[2] - cb[0]) * w * (cb[3] - cb[1]) * h * 0.8),
                                     "truncated": bool(min(cb) <= 0.0 or max(cb) >= 1.0), "emergency": False})
                jsonl_lines.append(json.dumps({"id": clip_id, "mp4": mp4_path.name, "timestamp_s": round(t_s, 4),
                                               "quality": "synthetic_omniverse", "objects": objs}))

            writer.release()
            rp.destroy() if hasattr(rp, "destroy") else None
            (out_dir / f"{clip_id}.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
            if box_lines:
                (out_dir / f"{clip_id}.boxes.jsonl").write_text("\n".join(box_lines) + "\n", encoding="utf-8")
            ev_lights = "on" if pat.emergency else "off"
            group = "active" if pat.emergency else ("off_parked" if scenario == "parked" else
                                                    ("off_driving" if pat.name == "off" else f"off_{pat.name}"))
            meta = {"id": clip_id, "split": split, "source": "omniverse", "vehicle": kind, "scenario": scenario,
                    "weather": weather, "wet": wet, "pattern": {"name": pat.name, "params": pat.params, "colours": pat.colours},
                    "camera": {"focal_mm": focal, "height_m": cam_h, "pitch": pitch, "yaw": yaw_c, "exposure_s": exposure,
                               "pwm_hz": sensor_cam.pwm_hz}, "ego_speed": ego_v, "civilians": [c[0] for c in civs]}
            (out_dir / f"{clip_id}.json").write_text(json.dumps(meta, indent=1))
            manifest_rows.append({"id": clip_id, "split": split, "weather": weather, "map": "omniverse_road",
                                  "scenario": scenario, "vehicle": f"omniverse.{kind}", "ev_lights": ev_lights,
                                  "coverage_group": group, "mp4": str(rel_dir / mp4_path.name),
                                  "frame_annotations": str(rel_dir / f"{clip_id}.jsonl"), "yolo_frames": 0,
                                  "lamp_reliable": True, "pattern": pat.name, "rolling_shutter_ms": 0.0,
                                  "exposure_ms": round(exposure * 1000, 3), "pwm_hz": sensor_cam.pwm_hz, "seq": clip_id})
            # Write the manifest after every clip so a crash keeps the finished clips usable.
            with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
                wr.writeheader()
                wr.writerows(manifest_rows)
            print(f"[{clip_idx + 1}/{args.clips}] wrote {clip_id} ({pat_name}, {weather}, {scenario})", flush=True)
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
