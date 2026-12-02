"""Render one dashcam close-up sequence as linear light passes (run inside Blender).

Usage::

    blender -b --factory-startup -P sim/blender/render_passes.py -- \
        --out ../dataset_syntetyczny/blender_v1/_passes/seq_0001 --seed 1 \
        [--scenario follow|oncoming|parked|crossing] [--vehicle ambulance_van|police_sedan|police_van|fire_truck] \
        [--tod day_clear|overcast|dusk|night|night_wet] [--frames 180] [--fps 30] [--res 1280x720]

For every frame five EEVEE renders are written as Radiance RGBE ``.hdr`` (linear,
scene-referred; OpenCV reads it natively):

* ``base/NNNN.hdr`` - the scene with all beacon groups off (sun, sky, street
  lights, head / tail lights on as the time of day requires),
* ``g0 .. g3/NNNN.hdr`` - *only* beacon group ``gK`` lit, white, strength 1
  (world, sun and every other light off).

Light transport is linear, so ``base + sum_k colour_k * drive_k * gK`` is the
frame with group ``k`` at any colour / intensity; ``sim/blender/compose.py``
uses this to synthesise flash patterns, LED PWM, exposure integration and a
rolling shutter (per-row drive) without re-rendering. Geometry motion blur is
rendered by EEVEE; bloom is added in compose.

``meta.json`` holds the sequence parameters and, per frame, the projected
boxes of the vehicles and of every visible lamp unit (occlusion tested with a
ray cast from the camera).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vehicles import GROUPS, VEHICLE_CLASS, build_gltf_vehicle, build_street, build_vehicle  # noqa: E402

SCENARIOS = ("follow", "oncoming", "parked", "crossing")
VEHICLES = ("ambulance_van", "police_sedan", "police_van", "fire_truck")
TODS = ("day_clear", "overcast", "dusk", "night", "night_wet")
LANE = 1.75


def parse() -> argparse.Namespace:
    """Arguments after ``--``."""
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scenario", choices=SCENARIOS)
    p.add_argument("--vehicle", choices=VEHICLES)
    p.add_argument("--tod", choices=TODS)
    p.add_argument("--frames", type=int, default=180)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--res", default="1280x720")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--raytracing", action="store_true", help="EEVEE ray-traced reflections (slower; wet roads)")
    p.add_argument("--no-motion-blur", action="store_true")
    p.add_argument("--civilians", type=int, default=-1, help="number of civilian cars (-1: random 0-3)")
    p.add_argument("--hdri", type=Path, help="photographic mode: equirectangular HDR panorama as light and background "
                   "(static camera at its centre, ground plane re-projects the panorama and catches shadows / beacon glow)")
    p.add_argument("--hdri-rot", type=float, default=129.2, help="panorama rotation about Z (deg) so that the road runs along +X")
    p.add_argument("--hdri-strength", type=float, default=1.0)
    p.add_argument("--cam-height", type=float, default=1.5, help="camera height in photographic mode (m)")
    p.add_argument("--lane", type=float, default=-0.65, help="lateral offset (m) of the EV lane in photographic mode")
    p.add_argument("--gltf", type=Path, help="textured glTF / GLB emergency vehicle used instead of the procedural one")
    p.add_argument("--gltf-length", type=float, default=6.9, help="length (m) the glTF model is scaled to")
    p.add_argument("--gltf-yaw", type=float, default=180.0, help="yaw (deg) that turns the model's front to +X")
    return p.parse_args(argv)


def smooth(u: float) -> float:
    """Smoothstep on [0, 1]."""
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def setup_world(tod: str, rng: random.Random):
    """Sky colour, sun and render settings for the time of day; return (world_bg_node, sun_obj, sun_energy)."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    sun_d = bpy.data.lights.new("sun", "SUN")
    sun = bpy.data.objects.new("sun", sun_d)
    scene.collection.objects.link(sun)
    az = rng.uniform(0, 2 * math.pi)
    if tod == "day_clear":
        col, strength, energy, elev, scol = (0.45, 0.6, 0.9), 1.0, rng.uniform(3.0, 5.0), rng.uniform(25, 65), (1, 0.97, 0.92)
    elif tod == "overcast":
        col, strength, energy, elev, scol = (0.6, 0.62, 0.66), 1.6, rng.uniform(0.3, 0.8), rng.uniform(30, 60), (1, 1, 1)
    elif tod == "dusk":
        col, strength, energy, elev, scol = (0.22, 0.18, 0.28), 0.35, rng.uniform(0.5, 1.2), rng.uniform(2, 8), (1, 0.55, 0.3)
    else:
        col, strength, energy, elev, scol = (0.008, 0.01, 0.02), 1.0, 0.0, 30, (1, 1, 1)
    bg.inputs["Color"].default_value = (*col, 1)
    bg.inputs["Strength"].default_value = strength
    sun_d.energy = energy
    sun_d.color = scol
    sun_d.angle = math.radians(1.0 if tod == "day_clear" else 10.0)
    sun.rotation_euler = Euler((math.radians(90 - elev), 0, az))
    return bg, strength, sun, energy


def setup_world_hdri(path: Path, rot_deg: float, strength: float):
    """Panorama world (light + background) with sun extraction for shadows; same return value as :func:`setup_world`."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    img = bpy.data.images.load(str(path))
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_deg))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength
    for attr, val in (("sun_threshold", 5.0), ("sun_angle", math.radians(2.0)), ("use_sun_shadow", True)):
        try:
            setattr(world, attr, val)
        except AttributeError:
            pass
    sun_d = bpy.data.lights.new("sun", "SUN")       # unused: the panorama's sun is extracted by EEVEE
    sun_d.energy = 0.0
    sun = bpy.data.objects.new("sun", sun_d)
    scene.collection.objects.link(sun)
    return bg, strength, sun, 0.0, img


def panorama_irradiance(img, strength: float) -> float:
    """Luminance of a white Lambertian ground lit by the panorama's upper hemisphere (radiance units)."""
    import numpy as np
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    rgb = px.reshape(h, w, 4)[..., :3]            # Blender stores rows bottom-up: row 0 is the nadir
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    lat = (np.arange(h) + 0.5) / h * math.pi - math.pi / 2
    up = lat > 0
    weight = np.sin(lat) * np.cos(lat) * (2 * math.pi / w) * (math.pi / h)
    e = float((lum[up].sum(axis=1) * weight[up]).sum())
    return strength * e / math.pi


def projected_ground(img, rot_deg: float, cam_loc, l0: float):
    """Large ground plane that shows the panorama as seen from the camera, modulated by the light it receives.

    Colour = panorama(view direction) * (received light / ``l0``): in the base pass this reproduces the
    photo with the vehicle's shadow, in a beacon pass it gives the beacon glow on the road.
    """
    bpy.ops.mesh.primitive_plane_add(size=600, location=(0, 0, 0))
    plane = bpy.context.active_object
    plane.name = "photo_ground"
    mat = bpy.data.materials.new("photo_ground")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sub = nt.nodes.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = tuple(cam_loc)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_deg))
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1, 1, 1, 1)
    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    div = nt.nodes.new("ShaderNodeVectorMath")
    div.operation = "SCALE"
    div.inputs["Scale"].default_value = 1.0 / max(l0, 1e-6)
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    emi = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(geo.outputs["Position"], sub.inputs[0])
    nt.links.new(sub.outputs["Vector"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    nt.links.new(s2r.outputs["Color"], div.inputs[0])
    nt.links.new(env.outputs["Color"], mul.inputs[0])
    nt.links.new(div.outputs["Vector"], mul.inputs[1])
    nt.links.new(mul.outputs["Vector"], emi.inputs["Color"])
    nt.links.new(emi.outputs["Emission"], out.inputs["Surface"])
    plane.data.materials.append(mat)
    return plane


def photo_motion(scenario: str, rng: random.Random, n: int, fps: int, cam_h: float, lane: float):
    """Static camera, EV receding (``follow``), approaching in the other lane (``oncoming``) or parked."""
    out, T = [], (n - 1) / fps
    if scenario == "oncoming":
        x0, v, y, yaw = rng.uniform(45, 70), -rng.uniform(6, 11), lane + 3.3, math.pi
    elif scenario == "parked":
        x0, v, y, yaw = rng.uniform(10, 22), 0.0, lane - 2.6, rng.choice([0.0, math.pi])
    else:
        x0, v, y, yaw = rng.uniform(7, 11), rng.uniform(2, 7), lane, 0.0
    for i in range(n):
        t = i / fps
        out.append(((0.0, 0.0, cam_h), 0.0, (x0 + v * t, y, 0.0), yaw, 0.0))
    return out, {"x0": x0, "v": v, "lane_y": y, "duration_s": T}


def place(obj, loc, yaw, frame):
    """Keyframe location / yaw of an object."""
    obj.location = loc
    obj.rotation_euler = (0, 0, yaw)
    obj.keyframe_insert("location", frame=frame)
    obj.keyframe_insert("rotation_euler", frame=frame)


def scenario_motion(name: str, rng: random.Random, n: int, fps: int, ev_len: float):
    """Per-frame ``(cam_loc, cam_yaw, ev_loc, ev_yaw, ev_speed)`` lists and scenario parameters."""
    T = (n - 1) / fps
    params: dict = {}
    out = []
    if name == "follow":
        ve = rng.choice([0.0, 0.0, rng.uniform(3, 12)])
        d0, d1 = rng.uniform(4, 14), rng.uniform(3.5, 12)
        lat = rng.choice([0.0, 0.0, 2 * LANE]) + rng.uniform(-0.3, 0.3)
        params = dict(ego_speed=ve, d0=d0, d1=d1, ev_lane_offset=lat)
        for i in range(n):
            t = i / fps
            cx = ve * t
            d = d0 + (d1 - d0) * smooth(t / T)
            out.append(((cx, -LANE, 1.35), 0.0, (cx + d + ev_len / 2, -LANE + lat, 0), 0.0, ve))
    elif name == "oncoming":
        ve = rng.choice([0.0, rng.uniform(2, 6)])
        dend = rng.uniform(4, 8)
        vev = rng.uniform(3, 7)
        x_start = dend + (ve + vev) * T
        params = dict(ego_speed=ve, ev_speed=vev, d_end=dend)
        for i in range(n):
            t = i / fps
            cx = ve * t
            ex = x_start - vev * t
            out.append(((cx, -LANE, 1.35), 0.0, (ex + ev_len / 2, LANE, 0), math.pi, vev))
    elif name == "parked":
        ve = rng.uniform(1.0, 4.0)
        dend = rng.uniform(3, 7)
        facing = rng.choice([0.0, math.pi])
        ey = rng.choice([-3.1, 3.9])
        x_ev = dend + ve * T
        params = dict(ego_speed=ve, d_end=dend, ev_side=ey, ev_facing=facing)
        for i in range(n):
            t = i / fps
            out.append(((ve * t, -LANE, 1.35), 0.0, (x_ev + ev_len / 2, ey, 0), facing, 0.0))
    elif name == "crossing":
        dist = rng.uniform(6, 12)
        vev = rng.uniform(3, 6)
        direction = rng.choice([1, -1])
        params = dict(distance=dist, ev_speed=vev, direction=direction)
        y0 = -direction * vev * T / 2
        for i in range(n):
            t = i / fps
            out.append(((-dist, -LANE, 1.35), 0.0, (0.0 - direction * LANE * 0.0, y0 + direction * vev * t, 0),
                        direction * math.pi / 2, vev))
    return out, params


def project_box(scene, cam, points, w, h):
    """Normalised ``xyxy`` box of world points (``None`` if behind the camera), plus truncation flag."""
    xs, ys, ok = [], [], False
    for p in points:
        v = world_to_camera_view(scene, cam, p)
        if v.z <= 0.05:
            continue
        ok = True
        xs.append(v.x)
        ys.append(1 - v.y)
    if not ok:
        return None, False
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    trunc = x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, 1), min(y2, 1)
    if x2 - x1 <= 1 / w or y2 - y1 <= 1 / h:
        return None, trunc
    return [round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)], trunc


def corners(obj):
    """World-space bounding-box corners of a mesh object."""
    return [obj.matrix_world @ Vector(c) for c in obj.bound_box]


def visible(scene, depsgraph, cam_loc, obj) -> bool:
    """True if a ray from the camera to the unit centre (or one of its face centres) hits the unit first."""
    cs = corners(obj)
    centre = sum(cs, Vector()) / 8
    probes = [centre] + [(centre * 0.4 + c * 0.6) for c in cs[::2]]
    for p in probes:
        d = p - cam_loc
        dist = d.length
        hit, _loc, _n, _i, hobj, _m = scene.ray_cast(depsgraph, cam_loc, d.normalized(), distance=dist + 0.05)
        if hit and hobj is not None and hobj.name == obj.name:
            return True
    return False


def main() -> None:
    """Build the scene, animate it and render the passes plus ``meta.json``."""
    args = parse()
    rng = random.Random(args.seed)
    scenario = args.scenario or rng.choice(SCENARIOS)
    vehicle = args.vehicle or rng.choice(VEHICLES)
    tod = args.tod or rng.choice(TODS)
    w, h = (int(v) for v in args.res.split("x"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    scene.frame_start, scene.frame_end = 1, args.frames
    scene.eevee.taa_render_samples = args.samples
    try:
        scene.eevee.use_raytracing = bool(args.raytracing)
    except AttributeError:
        pass
    scene.render.use_motion_blur = not args.no_motion_blur
    scene.render.motion_blur_shutter = rng.uniform(0.12, 0.35)
    scene.view_settings.view_transform = "Standard"
    im = scene.render.image_settings
    # Radiance RGBE (.hdr): linear float, readable by OpenCV without OpenEXR support.
    im.file_format = "HDR"
    im.color_mode = "RGB"

    night = tod in ("night", "night_wet")
    wet = tod == "night_wet" or (tod == "overcast" and rng.random() < 0.5)
    photo = args.hdri is not None
    if photo:
        tod, night, wet = "day_clear", False, False
        if scenario == "crossing":
            scenario = "follow"
        bg, bg_strength, sun, sun_energy, pano = setup_world_hdri(args.hdri, args.hdri_rot, args.hdri_strength)
        ambient_lights, ambient_mats = [], []
    else:
        bg, bg_strength, sun, sun_energy = setup_world(tod, rng)
        ambient_lights, ambient_mats = build_street(rng, wet, night, cross_road=scenario == "crossing")
    lens = rng.choice([(0.55, 0.6, 0.7), (0.2, 0.3, 0.75), (0.7, 0.7, 0.72)])
    if args.gltf:
        ev, rig, ev_parts = build_gltf_vehicle(str(args.gltf), vehicle, args.gltf_length, args.gltf_yaw, rng, "EV", lens_tint=lens)
        ev_len = ev_parts["dims"][0]
        lights_on_base = False
    else:
        ev, rig, ev_parts = build_vehicle(vehicle, rng, "EV", lens_tint=lens)
        ev_len = {"ambulance_van": 5.6, "police_van": 5.2, "fire_truck": 8.5}.get(vehicle, 4.8)
        lights_on_base = night or tod == "dusk" or rng.random() < 0.3
        for mat_key, s in (("head", 25.0), ("tail", 6.0)):
            ev_parts[mat_key].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = s if lights_on_base else 0.0
            ambient_mats.append(ev_parts[mat_key])

    if photo:
        motion, sparams = photo_motion(scenario, rng, args.frames, args.fps, args.cam_height, args.lane)
        projected_ground(pano, args.hdri_rot, motion[0][0], panorama_irradiance(pano, args.hdri_strength))
    else:
        motion, sparams = scenario_motion(scenario, rng, args.frames, args.fps, ev_len)
    cam_d = bpy.data.cameras.new("cam")
    cam_d.sensor_fit = "HORIZONTAL"
    fov = rng.uniform(80, 110)
    cam_d.angle = math.radians(fov)
    cam_d.clip_start = 0.1
    cam = bpy.data.objects.new("cam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam
    pitch0, roll0, yaw0 = rng.uniform(-3, 2), rng.uniform(-1.5, 1.5), rng.uniform(-4, 4)
    if scenario == "crossing":
        yaw0 = rng.uniform(-8, 8)
    shake = rng.uniform(0.05, 0.5)
    if photo:
        fov, pitch0, roll0, yaw0, shake = rng.uniform(70, 90), rng.uniform(-2, 0), 0.0, rng.uniform(-3, 3), 0.0
        cam_d.angle = math.radians(fov)
    jitter = [0.0, 0.0, 0.0]
    for i, (cl, cy, el, ey, _v) in enumerate(motion):
        f = i + 1
        # Smooth (AR(1)) camera shake: a per-frame white jitter would smear every frame.
        jitter = [0.85 * j + rng.gauss(0, shake * 0.3) for j in jitter]
        cam.location = cl
        cam.rotation_euler = Euler((math.radians(90 + pitch0 + jitter[0]), math.radians(roll0 + jitter[1]),
                                    math.radians(-90 + yaw0 + jitter[2]) + cy))
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)
        place(ev, el, ey, f)

    # Civilian traffic (labelled as "vehicle").
    civs = []
    n_civ = args.civilians if args.civilians >= 0 else (0 if photo else rng.randint(0, 3))
    T = (args.frames - 1) / args.fps
    for c in range(n_civ):
        kind = rng.choice(["civilian_sedan", "civilian_suv"])
        root, _r, parts = build_vehicle(kind, rng, f"CIV{c}")
        for k in ("head", "tail"):
            parts[k].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = (20.0 if k == "head" else 5.0) if lights_on_base else 0.0
            ambient_mats.append(parts[k])
        mode = rng.choice(["parked_far_side", "oncoming"]) if scenario not in ("oncoming", "parked") else "parked_far_side"
        if scenario == "crossing" or abs(sparams.get("ev_lane_offset", 0.0)) > 1.0:
            mode = "parked_far_side"   # the EV occupies the opposite lane: no oncoming traffic through it
        x0 = rng.uniform(10, 60) + c * 9
        v = rng.uniform(5, 12)
        for i in range(args.frames):
            t = i / args.fps
            if mode == "parked_far_side":
                loc, yaw = (x0, 3.9 if scenario != "parked" or sparams.get("ev_side", 0) < 0 else -3.1, 0), math.pi * rng.choice([0, 1]) if i == 0 else root.rotation_euler.z
                if scenario == "crossing" and abs(x0) < 8:
                    loc = (x0 + 12, loc[1], 0)
            else:
                loc, yaw = (x0 + 40 - v * t, LANE, 0), math.pi
            place(root, loc, yaw, i + 1)
        civs.append((root, kind))

    meta = {"seed": args.seed, "scenario": scenario, "vehicle": vehicle, "cls": VEHICLE_CLASS[vehicle], "tod": tod,
            "wet": wet, "fps": args.fps, "frames": args.frames, "size": [w, h], "fov_deg": fov,
            "camera": {"pitch": pitch0, "roll": roll0, "yaw": yaw0, "shake_deg": shake, "height_m": 1.35},
            "motion_blur_shutter": scene.render.motion_blur_shutter, "headlights_on": lights_on_base,
            "lens_tint": lens, "scenario_params": sparams, "civilians": [k for _r, k in civs],
            "groups": {g: [u.name for u in rig.units[g]] for g in GROUPS}, "blender": bpy.app.version_string,
            "hdri": str(args.hdri) if photo else None, "hdri_rot": args.hdri_rot if photo else None,
            "gltf": str(args.gltf) if args.gltf else None,
            "engine": "BLENDER_EEVEE", "samples": args.samples, "per_frame": []}

    out = args.out
    for d in ("base", *GROUPS):
        (out / d).mkdir(parents=True, exist_ok=True)

    def set_pass(name: str) -> None:
        amb = name == "base"
        bg.inputs["Strength"].default_value = bg_strength if amb else 0.0
        sun.data.energy = sun_energy if amb else 0.0
        for lo in ambient_lights:
            lo.data.energy = lo.get("e0", lo.data.energy) if amb else 0.0
        for m in ambient_mats:
            node = m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]
            if "e0" not in m:
                m["e0"] = node.default_value
            node.default_value = m["e0"] if amb else 0.0
        for g in GROUPS:
            rig.set_group(g, name == g)

    for lo in ambient_lights:
        lo["e0"] = lo.data.energy
    ev_meshes = [o for o in ev.children_recursive if o.type == "MESH"]
    t0 = time.time()
    for i in range(args.frames):
        f = i + 1
        scene.frame_set(f)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        cam_loc = cam.matrix_world.translation.copy()
        objs = []
        box, trunc = project_box(scene, cam, [c for o in ev_meshes for c in corners(o)], w, h)
        if box:
            lamps = []
            for g in GROUPS:
                for u in rig.units[g]:
                    lb, _t = project_box(scene, cam, corners(u), w, h)
                    if lb and visible(scene, depsgraph, cam_loc, u):
                        part = "_".join(u.name.split("_")[2:-1])
                        lamps.append({"name": u.name, "group": g, "part": part, "xyxy_norm": lb})
            objs.append({"cls": meta["cls"], "kind": vehicle, "track_id": 1, "xyxy_norm": box, "truncated": trunc,
                         "pixels": int((box[2] - box[0]) * w * (box[3] - box[1]) * h * 0.8), "emergency": True,
                         "lamps": lamps})
        for k, (root, kind) in enumerate(civs):
            meshes = [o for o in root.children_recursive if o.type == "MESH"]
            cb, ct = project_box(scene, cam, [c for o in meshes for c in corners(o)], w, h)
            if cb:
                objs.append({"cls": "vehicle", "kind": kind, "track_id": 100 + k, "xyxy_norm": cb, "truncated": ct,
                             "pixels": int((cb[2] - cb[0]) * w * (cb[3] - cb[1]) * h * 0.8), "emergency": False})
        meta["per_frame"].append({"f": i, "t": round(i / args.fps, 4), "objects": objs})
        for p in ("base", *GROUPS):
            set_pass(p)
            scene.render.filepath = str(out / p / f"{i:04d}.hdr")
            bpy.ops.render.render(write_still=True)
        if i % 30 == 0:
            print(f"[render_passes] frame {i}/{args.frames} {time.time() - t0:.1f}s", flush=True)
    meta["render_s"] = round(time.time() - t0, 1)
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"[render_passes] done {out} in {meta['render_s']}s", flush=True)


if __name__ == "__main__":
    main()
