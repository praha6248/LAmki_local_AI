"""Closed-loop CARLA simulation: emergency vehicle -> camera -> detector -> traffic-light preemption.

Scene: a signalised junction. The camera is a dashcam in a car waiting at the red light
(like the training data); it looks at the opposite approach, where an emergency vehicle
arrives with its beacons switched on. Each rendered frame goes to the detector process
(``detector_worker.py``, project environment) in synchronous mode, so the simulation
waits for the detector instead of running in real time. When the alarm holds for
``--debounce`` frames, the controller ends the current green (yellow, all-red) and gives
green to the emergency vehicle's approach, red to all others. When the vehicle has
cleared the junction the normal cycle resumes.

Outputs in ``--out``:
  closed_loop.mp4   camera view with detector boxes | top view with signal states and timers
  events.json       timestamps and latencies (signal on -> visible -> detected -> green -> cleared)
  frames.jsonl      per-frame detector output, ground truth and controller state

Runs in the CARLA client environment (``~/carla/venv``). Lamp positions and the beacon
glow come from the dataset generator (``--generator-dir``: lamp_mounts.json, beacon_boost.py).

Example:
  ~/carla/venv/bin/python sim/carla/closed_loop.py --out output/carla_sim/run1
  ~/carla/venv/bin/python sim/carla/closed_loop.py --factory my_pkg.models:build --out output/carla_sim/new_model
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import time
from pathlib import Path

import carla
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
W, H, FPS = 1280, 720, 30
TOP = 720  # top-view panel size
TLS = carla.TrafficLightState
VLS = carla.VehicleLightState
EV_MODELS = {"ambulance": "vehicle.ambulance.ford", "police": "vehicle.dodgecop.charger",
             "firetruck": "vehicle.firetruck.actors"}
BEACON_COLOURS = {"ambulance": {"L": "red", "R": "blue"}, "police": {"L": "red", "R": "blue"},
                  "firetruck": {"L": "red", "R": "red"}}
STATE_BGR = {TLS.Red: (40, 40, 230), TLS.Yellow: (0, 200, 255), TLS.Green: (60, 200, 60), TLS.Off: (90, 90, 90)}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# ----------------------------------------------------------------------------- detector process
class DetectorProcess:
    """Detector in a separate interpreter; one JSON result per frame sent."""

    def __init__(self, python: str, factory: str | None, models_dir: str | None, log_path: Path):
        cmd = [python, "-u", str(Path(__file__).with_name("detector_worker.py"))]
        if factory:
            cmd += ["--factory", factory]
        if models_dir:
            cmd += ["--models-dir", models_dir]
        self.err = open(log_path, "w")
        self.p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        self.p.stdin.write((json.dumps({"width": W, "height": H, "fps": FPS}) + "\n").encode())
        self.p.stdin.flush()
        ready = self.p.stdout.readline()
        if not ready:
            raise RuntimeError(f"detector worker failed, see {log_path}")
        self.info = json.loads(ready)

    def __call__(self, frame: np.ndarray) -> dict:
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("detector worker exited")
        return json.loads(line)

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=20)
        except Exception:
            self.p.kill()
        self.err.close()


# ----------------------------------------------------------------------------- signal controller
class SignalController:
    """Fixed-time cycle over the junction's signal heads plus emergency preemption.

    States: ``normal`` (cycle), ``clearing`` (current green -> yellow -> all red before the
    emergency green), ``preempt`` (emergency approach green, all others red) and ``restore``
    (emergency green -> yellow -> all red, then the cycle continues).
    """

    GREEN, YELLOW, ALL_RED = 8.0, 2.0, 1.0

    def __init__(self, group, ev_tl, start_tl):
        self.group = sorted(group, key=lambda t: t.id)
        self.ev_tl = ev_tl
        self.phase = [t.id for t in self.group].index(start_tl.id)
        self.state, self.t_state = "normal", 0.0
        self.sub, self.t_sub = "green", 0.0   # green / yellow / allred inside a phase
        for t in self.group:
            t.freeze(True)
        self._apply()

    def current(self):
        return self.group[self.phase]

    def _apply(self):
        for t in self.group:
            st = TLS.Red
            if self.state in ("normal", "clearing", "restore") and t.id == self.current().id:
                st = {"green": TLS.Green, "yellow": TLS.Yellow, "allred": TLS.Red}[self.sub]
            if self.state == "preempt" and t.id == self.ev_tl.id:
                st = TLS.Green
            if t.get_state() != st:
                t.set_state(st)

    def request_preempt(self, t):
        """Start preemption for the emergency approach (idempotent)."""
        if self.state in ("normal", "restore"):
            if self.current().id == self.ev_tl.id and self.sub == "green":
                self.state = "preempt"  # already green for the emergency vehicle: just hold it
            elif self.sub == "allred":
                self.state = "clearing"
            else:
                self.state, self.sub, self.t_sub = "clearing", "yellow", t
            self.t_state = t

    def release(self, t):
        """Emergency vehicle has cleared the junction: hand back to the cycle."""
        if self.state == "preempt":
            self.phase = [x.id for x in self.group].index(self.ev_tl.id)
            self.state, self.sub, self.t_sub, self.t_state = "restore", "yellow", t, t

    def step(self, t):
        dt = t - self.t_sub
        if self.state == "normal" or self.state == "restore":
            if self.sub == "green" and dt >= self.GREEN:
                self.sub, self.t_sub = "yellow", t
            elif self.sub == "yellow" and dt >= self.YELLOW:
                self.sub, self.t_sub = "allred", t
            elif self.sub == "allred" and dt >= self.ALL_RED:
                self.phase = (self.phase + 1) % len(self.group)
                self.sub, self.t_sub = "green", t
                if self.state == "restore":
                    self.state = "normal"
        elif self.state == "clearing":
            if self.sub == "yellow" and dt >= self.YELLOW:
                self.sub, self.t_sub = "allred", t
            elif self.sub == "allred" and dt >= self.ALL_RED:
                self.state, self.t_state = "preempt", t
        self._apply()

    def ev_green(self):
        return self.ev_tl.get_state() == TLS.Green


# ----------------------------------------------------------------------------- scene helpers
def weather(kind):
    p = carla.WeatherParameters()
    p.cloudiness, p.precipitation, p.precipitation_deposits, p.wetness = 30.0, 0.0, 0.0, 0.0
    p.sun_altitude_angle, p.sun_azimuth_angle, p.fog_density = 45.0, 120.0, 0.0
    if kind == "cloudy":
        p.cloudiness, p.sun_altitude_angle = 85.0, 35.0
    elif kind == "rain":
        p.cloudiness, p.precipitation, p.precipitation_deposits, p.wetness = 95.0, 60.0, 70.0, 90.0
    elif kind == "dusk":
        p.sun_altitude_angle = 4.0
    elif kind == "night":
        p.sun_altitude_angle = -25.0
    return p


def find_scene(world, rng, approach_m):
    """(ego_tl, ev_tl, cross_tl, approach): ev_tl faces ego_tl across the junction; the longest straight
    approach up to ``approach_m`` (tried in 10 m steps down to 40 m) is used."""
    for d in np.arange(approach_m, 39, -10):
        r = _find_scene(world, np.random.default_rng(rng.integers(1 << 30)), float(d))
        if r[0] is not None:
            return (*r, float(d))
    return None, None, None, None


def _find_scene(world, rng, approach_m):
    tls = [t for t in world.get_actors().filter("traffic.traffic_light") if t.get_stop_waypoints()]
    rng.shuffle(tls)
    for tl in tls:
        group = tl.get_group_traffic_lights()
        if len(group) < 3 or not tl.get_stop_waypoints()[0].previous(12):
            continue
        ey = tl.get_stop_waypoints()[0].transform.rotation.yaw
        for other in group:
            if other.id == tl.id or not other.get_stop_waypoints():
                continue
            d = (other.get_stop_waypoints()[0].transform.rotation.yaw - ey) % 360
            if not 160 < d < 200:
                continue
            st = other.get_stop_waypoints()[0]
            prev = st.previous(approach_m)
            if not prev or abs(((prev[0].transform.rotation.yaw - st.transform.rotation.yaw) + 180) % 360 - 180) > 20:
                continue  # want a straight approach so the camera sees the vehicle coming
            cross = [g for g in group if g.id not in (tl.id, other.id)]
            if cross:
                return tl, other, cross[0]
    return None, None, None


def spawn_on_wp(world, bp, wp, tries=10, step=3.0):
    for _ in range(tries):
        tf = wp.transform
        tf.location.z += 0.4
        a = world.try_spawn_actor(bp, tf)
        if a:
            return a
        nxt = wp.previous(step)
        if not nxt:
            return None
        wp = nxt[0]
    return None


def pinhole(points, inv, f, w, h):
    """World points (N,3) -> pixels with the CARLA camera convention (x fwd, y right, z up)."""
    p = inv @ np.c_[points, np.ones(len(points))].T
    z = np.maximum(p[0], 1e-3)
    return np.stack([w / 2 + f * p[1] / z, h / 2 - f * p[2] / z], 1)


# ----------------------------------------------------------------------------- drawing
class Painter:
    def __init__(self):
        self.f = {s: ImageFont.truetype(FONT, s) for s in (16, 18, 22, 24, 34)}
        self.fb = {s: ImageFont.truetype(FONT_B, s) for s in (16, 18, 22, 24, 34)}

    def text(self, img, items):
        """items: [(xy, text, rgb, size, bold)] drawn with a dark backdrop (Polish characters)."""
        im = Image.fromarray(img[..., ::-1])
        d = ImageDraw.Draw(im)
        for xy, s, col, size, bold in items:
            font = (self.fb if bold else self.f)[size]
            x0, y0, x1, y1 = d.textbbox(xy, s, font=font)
            d.rectangle((x0 - 4, y0 - 3, x1 + 4, y1 + 3), fill=(0, 0, 0))
            d.text(xy, s, font=font, fill=col)
        return np.asarray(im)[..., ::-1].copy()


def fmt(t):
    return "—" if t is None else f"{t:5.1f} s"


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--map", default="Town10HD_Opt")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ev", choices=list(EV_MODELS), default="ambulance")
    ap.add_argument("--weather", choices=["clear", "cloudy", "rain", "dusk", "night"], default="cloudy")
    ap.add_argument("--seconds", type=float, default=32.0)
    ap.add_argument("--signal-on", type=float, default=2.0, help="time [s] the beacons are switched on")
    ap.add_argument("--approach-m", type=float, default=120.0, help="EV start distance before its stop line")
    ap.add_argument("--ev-speed", type=float, default=45.0, help="EV desired speed [km/h]")
    ap.add_argument("--traffic", type=int, default=25)
    ap.add_argument("--debounce", type=int, default=3, help="consecutive alarm frames before preemption")
    ap.add_argument("--alarm", choices=["lights", "vehicle", "any"], default="lights",
                    help="detector signal that triggers preemption: warning-lights alarm, emergency-vehicle alarm, or either")
    ap.add_argument("--no-boost", action="store_true", help="do not paint the beacon glow (raw CARLA beacons)")
    ap.add_argument("--worker-python", default=str(ROOT / ".venv" / "bin" / "python"))
    ap.add_argument("--factory", default=None, help="detector factory module:callable (default: variant A)")
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--generator-dir", default=str(ROOT.parent / "generator_syntetyczny"))
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8900)
    a = ap.parse_args()

    sys.path.insert(0, a.generator_dir)
    import beacon_boost as bb  # noqa: E402
    import carla_gen as gen  # noqa: E402  (lamp_mounts.json projection helpers)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    client = carla.Client(a.host, a.port)
    client.set_timeout(180.0)
    world = client.get_world()
    if not world.get_map().name.endswith(a.map):
        world = client.load_world(a.map)
    settings = world.get_settings()
    settings.synchronous_mode, settings.fixed_delta_seconds = True, 1.0 / FPS
    world.apply_settings(settings)
    tm = client.get_trafficmanager(a.tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(a.seed)
    world.set_weather(weather(a.weather))
    night = a.weather == "night"
    lib = world.get_blueprint_library()
    for v in world.get_actors().filter("vehicle.*"):
        v.destroy()
    world.tick()

    actors, sensors, det = [], [], None
    try:
        ego_tl, ev_tl, cross_tl, approach = find_scene(world, rng, a.approach_m)
        if ego_tl is None:
            raise RuntimeError("no junction with a straight opposite approach on this map")
        group = ego_tl.get_group_traffic_lights()
        ctrl = SignalController(group, ev_tl, cross_tl)
        ego_stop = ego_tl.get_stop_waypoints()[0]
        ev_stops = ev_tl.get_stop_waypoints()
        ev_stop = ev_stops[len(ev_stops) // 2] if len(ev_stops) > 1 else ev_stops[0]
        stops = [w.transform.location for t in group for w in t.get_stop_waypoints()]
        center = carla.Location(x=float(np.mean([s.x for s in stops])), y=float(np.mean([s.y for s in stops])),
                                z=float(np.mean([s.z for s in stops])))

        ego = spawn_on_wp(world, lib.filter("vehicle.*mkz*")[0], ego_stop.previous(4.0)[0])
        actors.append(ego)
        ego.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
        ev = spawn_on_wp(world, lib.find(EV_MODELS[a.ev]), ev_stop.previous(approach)[0])
        print(f"junction: ego light {ego_tl.id}, EV light {ev_tl.id}, approach {approach:.0f} m", flush=True)
        if ev is None:
            raise RuntimeError("emergency vehicle spawn failed")
        actors.append(ev)
        ev_wp0 = world.get_map().get_waypoint(ev.get_location())

        # Background traffic, kept off the emergency vehicle's approach lane.
        civ_bps = [b for b in lib.filter("vehicle.*") if not (b.has_attribute("special_type") and
                   b.get_attribute("special_type").as_str() == "emergency") and int(b.get_attribute("number_of_wheels")) == 4]
        sps = sorted(world.get_map().get_spawn_points(), key=lambda s: s.location.distance(center))[:a.traffic * 3]
        rng.shuffle(sps)
        for sp in sps:
            if len(actors) - 2 >= a.traffic:
                break
            spw = world.get_map().get_waypoint(sp.location)
            if spw.road_id == ev_wp0.road_id and spw.lane_id == ev_wp0.lane_id:
                continue
            if min(sp.location.distance(x.get_location()) for x in (ego, ev)) < 10:
                continue
            bp = civ_bps[int(rng.integers(len(civ_bps)))]
            if bp.has_attribute("color"):
                bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
            v = world.try_spawn_actor(bp, sp)
            if v:
                actors.append(v)
                v.set_autopilot(True, a.tm_port)
                tm.update_vehicle_lights(v, True)

        ev.set_autopilot(True, a.tm_port)
        tm.ignore_lights_percentage(ev, 100)
        tm.ignore_signs_percentage(ev, 100)
        tm.auto_lane_change(ev, False)
        tm.set_desired_speed(ev, a.ev_speed)
        tm.distance_to_leading_vehicle(ev, 4)
        try:
            tm.set_route(ev, ["Straight"] * 3)
        except Exception:
            pass
        base_lights = VLS.Position | VLS.LowBeam

        # Cameras: dashcam RGB + instance mask (lamp boxes), top view over the junction.
        cam_tf = carla.Transform(carla.Location(x=1.05, z=1.45), carla.Rotation(pitch=-1.5))
        fov = 100.0
        f_px = W / (2 * np.tan(np.radians(fov) / 2))

        def camera(kind, tf, w, h, fv, parent=None, **extra):
            bp = lib.find(kind)
            for k, v in dict(image_size_x=w, image_size_y=h, fov=fv, **extra).items():
                if bp.has_attribute(k):
                    bp.set_attribute(k, str(v))
            s = world.spawn_actor(bp, tf, attach_to=parent) if parent else world.spawn_actor(bp, tf)
            q = queue.Queue()
            s.listen(q.put)
            sensors.append(s)
            return q

        q_rgb = camera("sensor.camera.rgb", cam_tf, W, H, fov, ego, post_process_profile="Dashcam")
        q_ins = camera("sensor.camera.instance_segmentation", cam_tf, W, H, fov, ego)
        top_alt = 62.0
        top_tf = carla.Transform(carla.Location(center.x, center.y, center.z + top_alt),
                                 carla.Rotation(pitch=-90, yaw=ego_stop.transform.rotation.yaw))
        q_top = camera("sensor.camera.rgb", top_tf, TOP, TOP, 90.0)
        f_top = TOP / 2.0
        top_inv = np.array(top_tf.get_inverse_matrix())

        det = DetectorProcess(a.worker_python, a.factory, a.models_dir, out / "detector_worker.log")
        print("detector:", det.info, flush=True)

        enc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                                "-pix_fmt", "bgr24", "-s", f"{W + TOP}x{H}", "-r", str(FPS), "-i", "-",
                                "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                str(out / "closed_loop.mp4")], stdin=subprocess.PIPE)
        painter = Painter()
        colours = BEACON_COLOURS[a.ev]
        flash_hz = 2.5
        ev_fwd0 = ev_stop.transform.get_forward_vector()
        ev_track = []
        ev_tl_loc = ev_stop.transform.location

        ev_events = dict(signal_on=None, ev_visible=None, first_raw_alarm=None, alarm=None, preempt_command=None,
                         ev_green=None, ev_at_stop_line=None, ev_cleared=None, restore=None, ev_min_speed_after_signal=None)
        streak, frames_log = 0, open(out / "frames.jsonl", "w")
        n_warm, n = 20, int(a.seconds * FPS)
        speeds = []
        for i in range(-n_warm, n):
            t = max(0, i) / FPS
            active = t >= a.signal_on
            ev.set_light_state(VLS((VLS.Special1 if active else VLS.NONE) | base_lights))
            if i >= 0:
                ctrl.step(t)
            world.tick()
            im, si, tp = q_rgb.get(timeout=60), q_ins.get(timeout=60), q_top.get(timeout=60)
            if i < 0:
                continue
            if active and ev_events["signal_on"] is None:
                ev_events["signal_on"] = t
            rgb = np.frombuffer(im.raw_data, np.uint8).reshape(H, W, 4)[..., :3].copy()
            lab = np.frombuffer(si.raw_data, np.uint8).reshape(H, W, 4)
            inst = lab[..., 1].astype(np.int32) | (lab[..., 0].astype(np.int32) << 8)
            inv = np.array(im.transform.get_inverse_matrix())

            # Ground truth: the dashcam has no lens distortion, so the projected 3D box is the EV box.
            # Its mask is the instance whose own pixel box overlaps that projection best (occluders
            # inside the projection have a different extent).
            gt_box, ev_mask = None, None
            pb = gen.project_box(ev, inv, f_px)
            if pb is not None and pb[2] > 0 and pb[0] < W and pb[3] > 0 and pb[1] < H:
                x0, y0, x1, y1 = (int(np.clip(v, 0, lim)) for v, lim in zip(pb, (W, H, W, H)))
                if x1 - x0 >= 2 and y1 - y0 >= 2:
                    sub = inst[y0:y1, x0:x1][np.isin(lab[y0:y1, x0:x1, 2], (14, 15, 16))]
                    best = 0.0
                    for uid in np.unique(sub):
                        ys, xs = np.nonzero(inst == uid)
                        bx = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
                        ix = max(0, min(bx[2], x1) - max(bx[0], x0)) * max(0, min(bx[3], y1) - max(bx[1], y0))
                        iou = ix / ((bx[2] - bx[0]) * (bx[3] - bx[1]) + (x1 - x0) * (y1 - y0) - ix)
                        if iou > best and iou > 0.3:
                            best, ev_mask = iou, inst == uid
                    if ev_mask is not None:
                        gt_box = (x0, y0, x1, y1)
            if gt_box and gt_box[2] - gt_box[0] >= 16 and ev_events["ev_visible"] is None and active:
                ev_events["ev_visible"] = t

            # Beacon glow on the calibrated lamp units (CARLA's own beacons are dim in daylight).
            lamps = []
            if ev_mask is not None:
                ys, xs = np.nonzero(ev_mask)
                lamps = gen.map_lamp_boxes(gen.project_lamps(ev, inv, im.transform.location, f_px), pb, gt_box, ys, xs)
            if active and lamps and not a.no_boost:
                units = bb.split_units(lamps, gt_box)
                ph = (t - a.signal_on) * flash_hz
                on = {"L": (ph % 1.0) < 0.5, "R": ((ph + 0.5) % 1.0) < 0.5}
                lit = [(s, b) for s, b in units if on[s]]
                if lit:
                    rgb = bb.paint(rgb, lit, colours, night, 0.95, ev_mask.astype(np.uint8))

            # Detector (synchronous: the world does not advance until it answers).
            res = det(rgb)
            raw = {"lights": bool(res.get("lights")), "vehicle": bool(res.get("emergency")) or bool(res["vehicles"])}
            alarm_raw = raw["lights"] or raw["vehicle"] if a.alarm == "any" else raw[a.alarm]
            if alarm_raw and ev_events["first_raw_alarm"] is None:
                ev_events["first_raw_alarm"] = t
            streak = streak + 1 if alarm_raw else 0
            if streak >= a.debounce and ev_events["alarm"] is None:
                ev_events["alarm"] = ev_events["preempt_command"] = t
            if ev_events["alarm"] is not None and ev_events["ev_cleared"] is None:
                ctrl.request_preempt(t)
            if ctrl.ev_green() and ev_events["ev_green"] is None and ev_events["alarm"] is not None:
                ev_events["ev_green"] = t

            loc = ev.get_location()
            v = ev.get_velocity()
            speed = 3.6 * float(np.hypot(v.x, v.y))
            if active:
                speeds.append(speed)
            past_stop = (loc - ev_tl_loc).x * ev_fwd0.x + (loc - ev_tl_loc).y * ev_fwd0.y
            if past_stop > 0 and ev_events["ev_at_stop_line"] is None:
                ev_events["ev_at_stop_line"] = t
            past_center = (loc - center).x * ev_fwd0.x + (loc - center).y * ev_fwd0.y
            if past_center > 18 and ev_events["ev_cleared"] is None:
                ev_events["ev_cleared"] = t
                ctrl.release(t)
                ev_events["restore"] = t
            if i % 3 == 0:
                ev_track.append([loc.x, loc.y])

            # ---- left panel: camera + detector output
            left = rgb.copy()
            labels = []
            if gt_box:
                cv2.rectangle(left, gt_box[:2], gt_box[2:], (0, 255, 0), 1)
                labels.append(((gt_box[0], gt_box[3] + 4), "EV (prawda)", (120, 255, 120), 16, False))
            for tid, tr in res.get("tracks", {}).items():
                bx = tr.get("box")
                if bx and tr.get("emergency_prob") is not None and not any(vv.get("track_id") == int(tid) for vv in res["vehicles"]):
                    cv2.rectangle(left, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (200, 200, 200), 1)
                    labels.append(((int(bx[0]), max(0, int(bx[1]) - 22)),
                                   f"#{tid} poj {tr['emergency_prob']:.2f} sw {tr['light_prob']:.2f}", (220, 220, 220), 16, False))
            for vv in res["vehicles"]:
                bx = vv["box_2d"]
                cv2.rectangle(left, tuple(bx[:2]), tuple(bx[2:]), (0, 0, 255), 3)
                labels.append(((bx[0], max(0, bx[1] - 26)), f"{vv.get('vehicle_type') or 'uprzywilejowany'} {vv['confidence']:.2f}",
                               (255, 80, 80), 18, True))
                if vv.get("lightbar_box_2d"):
                    lb = vv["lightbar_box_2d"]
                    cv2.rectangle(left, tuple(lb[:2]), tuple(lb[2:]), (0, 255, 255), 2)
            alarm_on = ev_events["alarm"] is not None and ev_events["ev_cleared"] is None
            hud = [((14, 12), "KAMERA (detektor)", (255, 255, 255), 22, True),
                   ((14, 46), f"alarm pojazdu: {'TAK' if raw['vehicle'] else 'nie'}   alarm świateł: {'TAK' if raw['lights'] else 'nie'}"
                              f"   {res.get('ms', 0):.0f} ms/klatkę", (255, 255, 255), 18, False)]
            if alarm_on:
                hud.append(((14, 78), "PRIORYTET DLA POJAZDU UPRZYWILEJOWANEGO", (255, 60, 60), 24, True))
            left = painter.text(left, labels + hud)

            # ---- right panel: top view, signal heads, EV track, timers
            top = np.frombuffer(tp.raw_data, np.uint8).reshape(TOP, TOP, 4)[..., :3].copy()
            top = (top * 0.75).astype(np.uint8)
            for tl in group:
                st = tl.get_state()
                for wpt in tl.get_stop_waypoints():
                    p = pinhole(np.array([[wpt.transform.location.x, wpt.transform.location.y, wpt.transform.location.z]]),
                                top_inv, f_top, TOP, TOP)[0]
                    cv2.circle(top, (int(p[0]), int(p[1])), 11, (0, 0, 0), -1)
                    cv2.circle(top, (int(p[0]), int(p[1])), 9, STATE_BGR.get(st, (90, 90, 90)), -1)
                    if tl.id == ev_tl.id:
                        cv2.circle(top, (int(p[0]), int(p[1])), 15, (255, 255, 255), 2)
            if len(ev_track) > 1:
                pts = pinhole(np.array([[x, y, center.z] for x, y in ev_track]), top_inv, f_top, TOP, TOP).astype(np.int32)
                cv2.polylines(top, [pts], False, (255, 120, 0), 2)
            for actor, col, lab_ in ((ev, (255, 120, 0), "EV"), (ego, (255, 255, 255), "kamera")):
                q = actor.get_location()
                p = pinhole(np.array([[q.x, q.y, q.z]]), top_inv, f_top, TOP, TOP)[0]
                if 0 <= p[0] < TOP and 0 <= p[1] < TOP:
                    cv2.circle(top, (int(p[0]), int(p[1])), 7, col, -1)
            e = ev_events
            rel = (lambda k: "" if e[k] is None or e["signal_on"] is None else f"  ({e[k] - e['signal_on']:+.1f})")
            lines = [((14, 12), "WIDOK Z GÓRY · sygnalizacja", (255, 255, 255), 22, True),
                     ((14, 50), f"t = {t:5.1f} s", (255, 255, 255), 34, True),
                     ((14, 100), "sterownik: " + {"normal": "cykl normalny", "clearing": "wygaszanie zielonego",
                                                  "preempt": "PRIORYTET – zielone dla EV", "restore": "powrót do cyklu"}[ctrl.state]
                      + ("" if ctrl.state == "preempt" else f" ({ {'green': 'zielone', 'yellow': 'żółte', 'allred': 'wszystkie czerwone'}[ctrl.sub]})"),
                      (230, 230, 230), 18, False),
                     ((14, 128), f"prędkość EV: {speed:4.0f} km/h", (230, 230, 230), 18, False),
                     ((14, TOP - 186), f"sygnał włączony   {fmt(e['signal_on'])}", (255, 255, 255), 18, False),
                     ((14, TOP - 158), f"EV widoczny       {fmt(e['ev_visible'])}{rel('ev_visible')}", (255, 255, 255), 18, False),
                     ((14, TOP - 130), f"wykrycie (alarm)  {fmt(e['alarm'])}{rel('alarm')}", (255, 210, 90), 18, True),
                     ((14, TOP - 102), f"zielone dla EV    {fmt(e['ev_green'])}{rel('ev_green')}", (120, 255, 120), 18, True),
                     ((14, TOP - 74), f"EV na linii stopu {fmt(e['ev_at_stop_line'])}{rel('ev_at_stop_line')}", (255, 255, 255), 18, False),
                     ((14, TOP - 46), f"EV opuścił skrzyż. {fmt(e['ev_cleared'])}{rel('ev_cleared')}", (255, 255, 255), 18, False)]
            top = painter.text(top, lines)
            enc.stdin.write(np.hstack([left, top]).tobytes())
            frames_log.write(json.dumps(dict(t=round(t, 4), beacons=active, gt_box=gt_box, lamps=[[p_, [round(x, 1) for x in b]] for p_, b in lamps],
                                             detector=res, alarm_raw=alarm_raw, controller=[ctrl.state, ctrl.sub],
                                             ev_light=str(ev_tl.get_state()), ev_speed_kmh=round(speed, 1))) + "\n")
            if i % 90 == 0:
                print(f"t={t:5.1f}s ctrl={ctrl.state}/{ctrl.sub} alarm={alarm_raw} det={res.get('ms')}ms", flush=True)
        enc.stdin.close()
        enc.wait()
        frames_log.close()
        e = ev_events
        if speeds:
            e["ev_min_speed_after_signal"] = round(min(speeds[int(FPS):]) if len(speeds) > FPS else min(speeds), 1)

        def lat(k, base="signal_on"):
            return None if e[k] is None or e[base] is None else round(e[k] - e[base], 3)
        summary = dict(
            scene=dict(map=a.map, ev=a.ev, weather=a.weather, seed=a.seed, approach_m=approach, ev_speed_kmh=a.ev_speed,
                       detector=det.info, alarm=a.alarm, debounce_frames=a.debounce, beacon_boost=not a.no_boost),
            events_s=e,
            latency_s=dict(signal_to_visible=lat("ev_visible"), signal_to_detection=lat("alarm"),
                           visible_to_detection=lat("alarm", "ev_visible"), signal_to_green=lat("ev_green"),
                           detection_to_green=lat("ev_green", "alarm"),
                           green_before_stop_line=None if e["ev_green"] is None or e["ev_at_stop_line"] is None
                           else round(e["ev_at_stop_line"] - e["ev_green"], 3)),
        )
        json.dump(summary, open(out / "events.json", "w"), indent=1)
        print(json.dumps(summary["latency_s"], indent=1))
        return 0
    finally:
        if det is not None:
            det.close()
        for s in sensors:
            try:
                s.stop()
                s.destroy()
            except Exception:
                pass
        for x in actors:
            try:
                x.destroy()
            except Exception:
                pass
        settings.synchronous_mode, settings.fixed_delta_seconds = False, None
        world.apply_settings(settings)


if __name__ == "__main__":
    sys.exit(main())
