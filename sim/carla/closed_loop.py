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
import shutil
import subprocess
import sys
import time
from pathlib import Path

import carla
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signal_controller import SignalController  # noqa: E402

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

    def __init__(self, python: str, factory: str | None, models_dir: str | None, log_path: Path, edge: dict | None = None):
        cmd = [python, "-u", str(Path(__file__).with_name("detector_worker.py"))]
        if factory:
            cmd += ["--factory", factory]
        if models_dir:
            cmd += ["--models-dir", models_dir]
        self.err = open(log_path, "w")
        self.p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        hdr = {"width": W, "height": H, "fps": FPS}
        if edge:
            hdr["edge"] = edge
        self.p.stdin.write((json.dumps(hdr) + "\n").encode())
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


# ----------------------------------------------------------------------------- MQTT plumbing
def ensure_broker(address: str, log_path: Path):
    """Return a broker process (minimal built-in broker) if nothing listens on ``address`` yet, else None."""
    import socket
    host, _, port = address.rpartition(":")
    with socket.socket() as s:
        s.settimeout(0.5)
        if s.connect_ex((host or "127.0.0.1", int(port))) == 0:
            return None
    mosq = shutil.which("mosquitto")
    cmd = [mosq, "-p", port] if mosq else [sys.executable, str(Path(__file__).with_name("mqtt_broker.py")), "--port", port,
                                         "--host", host or "127.0.0.1"]
    p = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
    for _ in range(50):
        time.sleep(0.1)
        with socket.socket() as s:
            if s.connect_ex((host or "127.0.0.1", int(port))) == 0:
                return p
    raise RuntimeError("MQTT broker did not start")


class SignalLink:
    """Simulator side of MQTT: waits for the controller's per-frame signal messages, publishes 'cleared'."""

    def __init__(self, address: str):
        import paho.mqtt.client as mqtt
        host, _, port = address.rpartition(":")
        self.q = queue.Queue()
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="carla-sim")
        self.c.on_message = lambda cl, u, msg: self.q.put((time.time(), msg.topic, json.loads(msg.payload)))
        self.c.connect(host or "127.0.0.1", int(port))
        self.c.subscribe([("lamki/+/signal", 0), ("lamki/ctl/ready", 1)])
        self.c.loop_start()
        self.last = {}

    def wait_ready(self, timeout=60.0):
        end = time.time() + timeout
        while time.time() < end:
            try:
                _, topic, m = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if topic == "lamki/ctl/ready":
                return m
        raise RuntimeError("signal controller did not come up")

    def wait_frame(self, frame: int, names, timeout=10.0):
        """Collect the signal messages of ``frame`` for all junctions (lockstep); returns {name: msg}."""
        got, end = {}, time.time() + timeout
        while len(got) < len(names) and time.time() < end:
            try:
                recv, topic, m = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            if topic.endswith("/signal") and m.get("frame") == frame:
                m["sim_received_unix"] = recv
                got[topic.split("/")[1]] = m
        self.last.update(got)
        return got

    def publish(self, topic, payload, qos=1):
        self.c.publish(topic, json.dumps(payload), qos=qos)

    def close(self):
        self.publish("lamki/ctl/stop", {})
        time.sleep(0.2)
        self.c.loop_stop()
        self.c.disconnect()


def downstream_junctions(world, stops, ev_stop, max_m=400.0, max_turn=30.0):
    """Signalised junctions straight ahead of ``ev_stop``: [(traffic_light, stop_waypoint, path_distance_m)] and the path."""
    def yawd(a, b):
        return abs(((a - b) + 180) % 360 - 180)
    wp, dist, y0, hits, path = ev_stop, 0.0, ev_stop.transform.rotation.yaw, [], []
    while dist < max_m:
        nx = wp.next(2.0)
        if not nx:
            break
        wp = min(nx, key=lambda q: yawd(q.transform.rotation.yaw, y0))
        dist += 2.0
        if yawd(wp.transform.rotation.yaw, y0) > max_turn:
            break
        path.append(wp.transform.location)
        if dist > 15:
            for tl, s in stops:
                if s.transform.location.distance(wp.transform.location) < 2.5 and yawd(s.transform.rotation.yaw, y0) < max_turn \
                        and all(h[0].id != tl.id for h in hits):
                    hits.append((tl, s, dist))
    return hits, path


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


def find_scene(world, rng, approach_m, accept=None):
    """(ego_tl, ev_tl, cross_tl, approach): ev_tl faces ego_tl across the junction; the longest straight
    approach up to ``approach_m`` (tried in 10 m steps down to 40 m) is used."""
    for d in np.arange(approach_m, 39, -10):
        r = _find_scene(world, np.random.default_rng(rng.integers(1 << 30)), float(d), accept)
        if r[0] is not None:
            return (*r, float(d))
    return None, None, None, None


def _find_scene(world, rng, approach_m, accept=None):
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
            if cross and (accept is None or accept(other)):
                return tl, other, cross[0]
    return None, None, None


def ev_stop_of(tl):
    """The stop waypoint used for the emergency vehicle's lane (middle lane of the approach)."""
    st = tl.get_stop_waypoints()
    return st[len(st) // 2] if len(st) > 1 else st[0]


def yield_route(ev, others, route_xy: np.ndarray, stuck: dict, t: float, ahead_m=60.0, hold_s=1.0) -> list:
    """Emulate traffic pulling over: a vehicle standing on the EV route ahead of the EV for more than
    ``hold_s`` is moved out of the scene. Returns the ids removed in this call (logged in events.json)."""
    el = ev.get_location()
    ef = ev.get_transform().get_forward_vector()
    removed = []
    for o in others:
        gone = stuck.setdefault("_gone", set())
        if not o.is_alive or o.id in gone:
            continue
        ol = o.get_location()
        ahead = (ol.x - el.x) * ef.x + (ol.y - el.y) * ef.y
        if not 0 < ahead < ahead_m:
            stuck.pop(o.id, None)
            continue
        on_route = np.min(np.hypot(route_xy[:, 0] - ol.x, route_xy[:, 1] - ol.y)) < 1.8
        vel = o.get_velocity()
        if on_route and np.hypot(vel.x, vel.y) < 1.0:
            t0 = stuck.setdefault(o.id, t)
            if t - t0 >= hold_s:
                o.set_autopilot(False)
                o.set_simulate_physics(False)
                o.set_transform(carla.Transform(carla.Location(ol.x, ol.y, ol.z - 500.0)))
                stuck.pop(o.id, None)
                gone.add(o.id)
                removed.append(o.id)
        else:
            stuck.pop(o.id, None)
    return removed


def pursuit_control(veh, path: np.ndarray, v_target: float, others) -> "carla.VehicleControl":
    """Pure-pursuit steering along ``path`` (N, 2) at ``v_target`` m/s, braking for vehicles ahead.

    Used for the emergency vehicle: it ignores red lights (as with the Traffic Manager) but keeps a
    fixed route and speed, which the corridor needs."""
    tf = veh.get_transform()
    p = np.array([tf.location.x, tf.location.y])
    yaw = np.radians(tf.rotation.yaw)
    hd = np.array([np.cos(yaw), np.sin(yaw)])
    vel = veh.get_velocity()
    v = float(np.hypot(vel.x, vel.y))
    i0 = int(np.argmin(((path - p) ** 2).sum(1)))
    ld = max(6.0, 0.9 * v)
    d = np.linalg.norm(path[i0:] - p, axis=1)
    j = i0 + int(np.argmax(d >= ld)) if (d >= ld).any() else len(path) - 1
    tgt = path[j] - p
    alpha = np.arctan2(hd[0] * tgt[1] - hd[1] * tgt[0], hd @ tgt)
    wb = 2.0 * veh.bounding_box.extent.x * 0.6
    steer = float(np.clip(np.arctan2(2 * wb * np.sin(alpha), ld) / np.radians(40), -1, 1))
    # Vehicles in the lane ahead.
    gap = 1e9
    for o in others:
        if o.id == veh.id:
            continue
        ol = o.get_location()
        r = np.array([ol.x - p[0], ol.y - p[1]])
        fwd_d, lat = r @ hd, abs(hd[0] * r[1] - hd[1] * r[0])
        if 0 < fwd_d < 40 and lat < 2.0:
            gap = min(gap, fwd_d - veh.bounding_box.extent.x - o.bounding_box.extent.x)
    vt = v_target if gap > max(10.0, 1.6 * v) else max(0.0, v_target * (gap - 4.0) / max(10.0, 1.6 * v))
    err = vt - v
    if j >= len(path) - 2:
        err = -v
    if err >= 0:
        return carla.VehicleControl(throttle=float(np.clip(0.35 + 0.15 * err, 0, 0.9)), steer=steer)
    return carla.VehicleControl(throttle=0.0, brake=float(np.clip(-0.25 * err, 0, 1)), steer=steer)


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
    ap.add_argument("--control", choices=["mqtt", "inproc"], default="mqtt",
                    help="mqtt: edge detector -> MQTT -> signal_controller.py process (default); inproc: old in-process controller")
    ap.add_argument("--mqtt", default="127.0.0.1:18830", help="MQTT broker host:port (started if nothing listens there)")
    ap.add_argument("--camera", choices=["ego", "pole"], default="ego",
                    help="ego: dashcam of the car waiting across the junction; pole: static camera at the junction facing the EV approach")
    ap.add_argument("--pole-ahead", type=float, default=6.0, help="pole camera: metres past the EV stop line")
    ap.add_argument("--pole-height", type=float, default=1.6, help="pole camera: height above the road [m]")
    ap.add_argument("--ev-driver", choices=["pursuit", "tm"], default="pursuit",
                    help="pursuit: own path follower on the straight route (TM ignores set_path); tm: Traffic Manager")
    ap.add_argument("--corridor", type=int, default=1, help="signalised junctions on the EV route; the camera is at the first")
    ap.add_argument("--require-approach", type=int, default=1, help="priority only when the EV track is approaching")
    ap.add_argument("--lead-s", type=float, default=8.0, help="downstream junctions pre-empt at this predicted arrival time")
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
    link = ctl_proc = broker = None
    for x in world.get_actors().filter("sensor.*"):  # sensors left behind by crashed earlier runs
        x.destroy()
    try:
        all_stops = [(t_, s_) for t_ in world.get_actors().filter("traffic.traffic_light") for s_ in t_.get_stop_waypoints()]

        def accept(tl):
            return a.corridor <= 1 or len(downstream_junctions(world, all_stops, ev_stop_of(tl))[0]) >= a.corridor - 1
        ego_tl, ev_tl, cross_tl, approach = find_scene(world, rng, a.approach_m, accept)
        if ego_tl is None:
            raise RuntimeError("no junction with a straight opposite approach (and the requested corridor) on this map")
        group = ego_tl.get_group_traffic_lights()
        ego_stop = ego_tl.get_stop_waypoints()[0]
        ev_stop = ev_stop_of(ev_tl)

        def centre_of(grp):
            st = [w.transform.location for t_ in grp for w in t_.get_stop_waypoints()]
            return carla.Location(x=float(np.mean([q.x for q in st])), y=float(np.mean([q.y for q in st])),
                                  z=float(np.mean([q.z for q in st])))
        center = centre_of(group)
        junctions = [dict(name="J1", tl=ev_tl, start=cross_tl, stop=ev_stop, offset=0.0, center=center, group=group)]
        ev_path = []
        if a.corridor > 1:
            down, ev_path = downstream_junctions(world, all_stops, ev_stop)
            for k, (tl_k, st_k, d_k) in enumerate(down[:a.corridor - 1]):
                grp = tl_k.get_group_traffic_lights()
                yk = st_k.transform.rotation.yaw
                cross_k = [g for g in grp if g.id != tl_k.id and g.get_stop_waypoints()
                           and 45 < (g.get_stop_waypoints()[0].transform.rotation.yaw - yk) % 360 < 315
                           and not 135 < (g.get_stop_waypoints()[0].transform.rotation.yaw - yk) % 360 < 225]
                start_k = (cross_k or [g for g in grp if g.id != tl_k.id])[0]
                junctions.append(dict(name=f"J{k + 2}", tl=tl_k, start=start_k, stop=st_k, offset=d_k,
                                      center=centre_of(grp), group=grp))
        names = [j["name"] for j in junctions]
        print("junctions:", [(j["name"], j["tl"].id, j["start"].id, round(j["offset"], 1)) for j in junctions], flush=True)
        ctrl = SignalController(group, ev_tl, cross_tl) if a.control == "inproc" else None

        ego = spawn_on_wp(world, lib.filter("vehicle.*mkz*")[0], ego_stop.previous(4.0)[0])
        actors.append(ego)
        ego.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
        ev = spawn_on_wp(world, lib.find(EV_MODELS[a.ev]), ev_stop.previous(approach)[0])
        print(f"junction: ego light {ego_tl.id}, EV light {ev_tl.id}, approach {approach:.0f} m", flush=True)
        if ev is None:
            raise RuntimeError("emergency vehicle spawn failed")
        actors.append(ev)
        ev_wp0 = ev_stop.previous(approach)[0]  # the actor location is not valid before the first tick

        drive_path = []
        if a.ev_driver == "pursuit":
            # Straight waypoint path from the spawn point through J1 (and the corridor) for the pursuit driver.
            def yawd(p_, q_):
                return abs(((p_ - q_) + 180) % 360 - 180)
            # (an actor's location is only valid after the first tick, so start from the spawn waypoint)
            wp = (ev_stop.previous(approach + 10) or [ev_stop])[0]
            y0 = ev_stop.transform.rotation.yaw
            for _ in range(int((approach + 500) / 2)):
                drive_path.append(wp.transform.location)
                nx = wp.next(2.0)
                if not nx:
                    break
                wp = min(nx, key=lambda q: yawd(q.transform.rotation.yaw, y0))
                if yawd(wp.transform.rotation.yaw, y0) > 40:
                    break  # end of the straight route: the EV stops there
            drive_path = np.array([[q.x, q.y] for q in drive_path])
        # The EV route as a polyline (also used to keep background traffic off it).
        route_xy = drive_path if len(drive_path) else np.array([[q.transform.location.x, q.transform.location.y]
                                                                for q in [ev_wp0] + ev_wp0.next_until_lane_end(2.0)])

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
            if np.min(np.hypot(route_xy[:, 0] - sp.location.x, route_xy[:, 1] - sp.location.y)) < 4.0:
                continue  # not on the EV route (queues there would block it; real traffic pulls over)
            if min(sp.location.distance(w_.transform.location) for w_ in (ego_stop, ev_wp0)) < 10:
                continue
            bp = civ_bps[int(rng.integers(len(civ_bps)))]
            if bp.has_attribute("color"):
                bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
            v = world.try_spawn_actor(bp, sp)
            if v:
                actors.append(v)
                v.set_autopilot(True, a.tm_port)
                tm.update_vehicle_lights(v, True)

        if a.ev_driver != "pursuit":
            ev.set_autopilot(True, a.tm_port)
        tm.ignore_lights_percentage(ev, 100)
        tm.ignore_signs_percentage(ev, 100)
        tm.auto_lane_change(ev, False)
        tm.set_desired_speed(ev, a.ev_speed)
        tm.distance_to_leading_vehicle(ev, 4)
        try:
            if a.ev_driver == "tm":
                tm.set_route(ev, ["Straight"] * 3)
        except Exception as exc:
            print("route not set:", exc, flush=True)
        base_lights = VLS.Position | VLS.LowBeam

        # Cameras: dashcam RGB + instance mask (lamp boxes), top view over the junction.
        cam_tf = carla.Transform(carla.Location(x=1.05, z=1.45), carla.Rotation(pitch=-1.5))
        cam_parent = ego
        if a.camera == "pole":
            # Static camera at the junction, in line with the lane opposite to the EV approach and
            # ``--pole-ahead`` metres past the EV stop line, looking up the approach at dashcam height
            # (the view of a car that has just crossed the junction, i.e. the training domain).
            wp, opp = ev_stop, None
            while True:
                lw = wp.get_left_lane()
                if lw is None or lw.lane_type != carla.LaneType.Driving:
                    break
                if lw.lane_id * wp.lane_id < 0:
                    opp = lw
                    break
                wp = lw
            fwd_ = ev_stop.transform.get_forward_vector()
            if opp is not None:
                base = opp.transform.location
            else:
                rv = wp.transform.get_right_vector()
                base = wp.transform.location - carla.Location(rv.x * 3.5, rv.y * 3.5, 0)
            cam_tf = carla.Transform(carla.Location(base.x + fwd_.x * a.pole_ahead, base.y + fwd_.y * a.pole_ahead,
                                                    ev_stop.transform.location.z + a.pole_height),
                                     carla.Rotation(pitch=-2.0, yaw=ev_stop.transform.rotation.yaw + 180.0))
            cam_parent = None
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

        q_rgb = camera("sensor.camera.rgb", cam_tf, W, H, fov, cam_parent, post_process_profile="Dashcam")
        q_ins = camera("sensor.camera.instance_segmentation", cam_tf, W, H, fov, cam_parent)
        last_c = junctions[-1]["center"]
        view_c = carla.Location((center.x + last_c.x) / 2, (center.y + last_c.y) / 2, center.z)
        top_alt = max(62.0, center.distance(last_c) / 2 + 30.0)
        top_tf = carla.Transform(carla.Location(view_c.x, view_c.y, center.z + top_alt),
                                 carla.Rotation(pitch=-90, yaw=ego_stop.transform.rotation.yaw))
        q_top = camera("sensor.camera.rgb", top_tf, TOP, TOP, 90.0)
        f_top = TOP / 2.0
        top_inv = np.array(top_tf.get_inverse_matrix())

        # One tick to read the dashcam pose: stop-line row, horizon and camera height for the ETA estimator.
        world.tick()
        im0 = q_rgb.get(timeout=60)
        q_ins.get(timeout=60)
        q_top.get(timeout=60)
        inv0 = np.array(im0.transform.get_inverse_matrix())
        sl = ev_stop.transform.location
        y_sl = float(pinhole(np.array([[sl.x, sl.y, sl.z]]), inv0, f_px, W, H)[0][1]) / H
        cam_h = im0.transform.location.z - ev_stop.transform.location.z
        horizon = (H / 2 + f_px * np.tan(np.radians(im0.transform.rotation.pitch))) / H
        approach_cfg = dict(horizon_y=round(float(horizon), 5), stop_line_y=round(y_sl, 5), focal_px=round(float(f_px), 2),
                            camera_height_m=round(float(cam_h), 3), image_height_px=H)
        print("approach config:", approach_cfg, flush=True)
        broker = link = ctl_proc = None
        if a.control == "mqtt":
            broker = ensure_broker(a.mqtt, out / "broker.log")
            link = SignalLink(a.mqtt)
            jargs = []
            for j in junctions:
                jargs += ["--junction", f"{j['name']}:{j['tl'].id}:{j['start'].id}:{j['offset']:.1f}:"
                          + ("cam" if j["name"] == "J1" else "") + ":" + ",".join(str(g.id) for g in j["group"])]
            ctl_proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).with_name("signal_controller.py")), "--mqtt", a.mqtt,
                                         "--require-approach", str(a.require_approach), "--lead-s", str(a.lead_s),
                                         "--host", a.host, "--port", str(a.port), "--log", str(out / "controller_msgs.jsonl"), *jargs],
                                        stdout=open(out / "controller.log", "w"), stderr=subprocess.STDOUT)
            print("controller:", link.wait_ready(), flush=True)
        edge = dict(junction="J1", mqtt=a.mqtt, alarm=a.alarm, debounce=a.debounce, approach=approach_cfg) if link else None
        det = DetectorProcess(a.worker_python, a.factory, a.models_dir, out / "detector_worker.log", edge)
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
        stuck, yielded = {}, []
        j1_dist = None
        jev = {j["name"]: dict(request=None, reason=None, ev_green=None, at_stop=None, cleared=None) for j in junctions}
        light_log = {j["name"]: [] for j in junctions}
        lat_rows = []
        half_len = ev.bounding_box.extent.x
        state_txt = ("normal", "green")
        n_warm, n = 20, int(a.seconds * FPS)
        speeds = []
        for i in range(-n_warm, n):
            t = max(0, i) / FPS
            active = t >= a.signal_on
            ev.set_light_state(VLS((VLS.Special1 if active else VLS.NONE) | base_lights))
            if len(drive_path) and i >= 0:
                removed_now = yield_route(ev, actors[2:], route_xy, stuck, t)
                for rid in removed_now:
                    yielded.append([round(t, 3), rid])
            if len(drive_path):
                ctl_ = pursuit_control(ev, drive_path, a.ev_speed / 3.6, world.get_actors().filter("vehicle.*"))
                ev.apply_control(ctl_)
                if i % 10 == 0 and i < 90 and os.environ.get("CL_DEBUG"):
                    tfd = ev.get_transform()
                    print("pursuit", i, round(tfd.location.x, 2), round(tfd.location.y, 2), round(tfd.rotation.yaw, 1),
                          drive_path[:3].round(1).tolist(), round(ctl_.throttle, 2), round(ctl_.steer, 2), round(ctl_.brake, 2), flush=True)
            if i >= 0 and ctrl is not None:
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
            edge_msg = res.get("edge")
            if edge_msg is not None:
                alarm_raw, alarm_deb = bool(edge_msg["alarm_raw"]), bool(edge_msg["alarm"])
            else:
                alarm_raw = raw["lights"] or raw["vehicle"] if a.alarm == "any" else raw[a.alarm]
                streak = streak + 1 if alarm_raw else 0
                alarm_deb = streak >= a.debounce
            if alarm_raw and ev_events["first_raw_alarm"] is None:
                ev_events["first_raw_alarm"] = t
            if alarm_deb and ev_events["alarm"] is None:
                ev_events["alarm"] = t
            sig = {}
            if link is not None:
                sig = link.wait_frame(i, names)
                if len(sig) < len(names):
                    print(f"warning: frame {i}: signal messages missing for {set(names) - set(sig)}", flush=True)
                for nm, m in sig.items():
                    if m.get("requested") is not None and jev[nm]["request"] is None:
                        jev[nm]["request"], jev[nm]["reason"] = m["requested"], m.get("reason")
                m1 = sig.get("J1")
                if m1:
                    state_txt = (m1["state"], m1["sub"])
                    if m1.get("det_published_unix"):
                        lat_rows.append(dict(t=t, detector_ms=res.get("ms"),
                                             mqtt_det_ms=1000 * (m1["det_received_unix"] - m1["det_published_unix"]),
                                             controller_ms=1000 * (m1["applied_unix"] - m1["det_received_unix"]),
                                             mqtt_signal_ms=1000 * (m1["sim_received_unix"] - m1["applied_unix"])))
            else:
                if alarm_deb and jev["J1"]["request"] is None:
                    jev["J1"]["request"], jev["J1"]["reason"] = t, "alarm (in-process)"
                if jev["J1"]["request"] is not None and jev["J1"]["cleared"] is None:
                    ctrl.request_preempt(t)
                state_txt = (ctrl.state, ctrl.sub)
            if jev["J1"]["request"] is not None and ev_events["preempt_command"] is None:
                ev_events["preempt_command"] = jev["J1"]["request"]

            loc = ev.get_location()
            v = ev.get_velocity()
            speed = 3.6 * float(np.hypot(v.x, v.y))
            if active:
                speeds.append(speed)
            for j in junctions:
                nm, st_ = j["name"], j["tl"].get_state()
                light_log[nm].append((t, str(st_)))
                if st_ == TLS.Green and jev[nm]["request"] is not None and jev[nm]["ev_green"] is None:
                    jev[nm]["ev_green"] = t
                sl_loc, fwd = j["stop"].transform.location, j["stop"].transform.get_forward_vector()
                front = (loc - sl_loc).x * fwd.x + (loc - sl_loc).y * fwd.y + half_len
                if nm == "J1":
                    j1_dist = -front
                if front > 0 and jev[nm]["at_stop"] is None and (nm == "J1" or jev["J1"]["at_stop"] is not None):
                    jev[nm]["at_stop"] = t
                pc = (loc - j["center"]).x * fwd.x + (loc - j["center"]).y * fwd.y
                if pc > 18 and jev[nm]["at_stop"] is not None and jev[nm]["cleared"] is None:
                    jev[nm]["cleared"] = t
                    if link is not None:
                        link.publish(f"lamki/{nm}/cleared", {"t": t})
                    elif nm == "J1":
                        ctrl.release(t)
            ev_events["ev_green"] = jev["J1"]["ev_green"]
            ev_events["ev_at_stop_line"] = jev["J1"]["at_stop"]
            if jev["J1"]["cleared"] is not None and ev_events["ev_cleared"] is None:
                ev_events["ev_cleared"] = ev_events["restore"] = jev["J1"]["cleared"]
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
            alarm_on = jev["J1"]["request"] is not None and ev_events["ev_cleared"] is None
            ev_est = (edge_msg or {}).get("ev") or {}
            hud = [((14, 12), "KAMERA (detektor)", (255, 255, 255), 22, True),
                   ((14, 46), f"alarm pojazdu: {'TAK' if raw['vehicle'] else 'nie'}   alarm świateł: {'TAK' if raw['lights'] else 'nie'}"
                              f"   {res.get('ms', 0):.0f} ms/klatkę", (255, 255, 255), 18, False)]
            if ev_est.get("direction"):
                dir_pl = {"approaching": "zbliża się", "receding": "oddala się", "crossing": "przejeżdża w poprzek",
                          "stationary": "stoi", "unknown": "?"}.get(ev_est["direction"], ev_est["direction"])
                eta_s = "—" if ev_est.get("eta_s") is None else f"{ev_est['eta_s']:.1f} s"
                hud.append(((14, H - 40), f"EV #{ev_est.get('track_id')}: {dir_pl}, ETA do linii stopu {eta_s}"
                            + ("" if ev_est.get("speed_mps") is None else f", {3.6 * ev_est['speed_mps']:.0f} km/h"),
                            (255, 230, 120), 18, True))
            if alarm_on:
                hud.append(((14, 78), "PRIORYTET DLA POJAZDU UPRZYWILEJOWANEGO (MQTT)" if link else
                            "PRIORYTET DLA POJAZDU UPRZYWILEJOWANEGO", (255, 60, 60), 24, True))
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
                     ((14, 100), "sterownik J1: " + {"normal": "cykl normalny", "clearing": "wygaszanie zielonego",
                                                     "preempt": "PRIORYTET – zielone dla EV", "restore": "powrót do cyklu"}[state_txt[0]]
                      + ("" if state_txt[0] == "preempt" else f" ({ {'green': 'zielone', 'yellow': 'żółte', 'allred': 'wszystkie czerwone'}[state_txt[1]]})"),
                      (230, 230, 230), 18, False),
                     ((14, 128), f"prędkość EV: {speed:4.0f} km/h", (230, 230, 230), 18, False),
                     *[((14, 156 + 26 * k), f"{j['name']} (+{j['offset']:.0f} m): " + (sig.get(j['name'], {}).get('state', '') or '')
                        + ("" if sig.get(j['name'], {}).get('eta_s') is None else f", ETA {sig[j['name']]['eta_s']:.1f} s")
                        + ("" if jev[j['name']]['ev_green'] is None else f", zielone {jev[j['name']]['ev_green']:.1f} s"),
                        (200, 230, 255), 18, False) for k, j in enumerate(junctions[1:])],
                     ((14, TOP - 186), f"sygnał włączony   {fmt(e['signal_on'])}", (255, 255, 255), 18, False),
                     ((14, TOP - 158), f"EV widoczny       {fmt(e['ev_visible'])}{rel('ev_visible')}", (255, 255, 255), 18, False),
                     ((14, TOP - 130), f"wykrycie (alarm)  {fmt(e['alarm'])}{rel('alarm')}", (255, 210, 90), 18, True),
                     ((14, TOP - 102), f"zielone dla EV    {fmt(e['ev_green'])}{rel('ev_green')}", (120, 255, 120), 18, True),
                     ((14, TOP - 74), f"EV na linii stopu {fmt(e['ev_at_stop_line'])}{rel('ev_at_stop_line')}", (255, 255, 255), 18, False),
                     ((14, TOP - 46), f"EV opuścił skrzyż. {fmt(e['ev_cleared'])}{rel('ev_cleared')}", (255, 255, 255), 18, False)]
            top = painter.text(top, lines)
            enc.stdin.write(np.hstack([left, top]).tobytes())
            frames_log.write(json.dumps(dict(t=round(t, 4), beacons=active, gt_box=gt_box, lamps=[[p_, [round(x, 1) for x in b]] for p_, b in lamps],
                                             detector=res, alarm_raw=alarm_raw, alarm=alarm_deb, controller=list(state_txt),
                                             signals={nm: m for nm, m in sig.items()}, lights={j["name"]: light_log[j["name"]][-1][1] for j in junctions},
                                             ev_light=str(ev_tl.get_state()), ev_speed_kmh=round(speed, 1),
                                             ev_xy=[round(loc.x, 2), round(loc.y, 2)], ev_dist_to_stop_m=round(j1_dist, 2))) + "\n")
            if i % 90 == 0:
                print(f"t={t:5.1f}s ctrl={state_txt} alarm={alarm_raw} det={res.get('ms')}ms ev={ev_est}", flush=True)
        enc.stdin.close()
        enc.wait()
        frames_log.close()
        e = ev_events
        if speeds:
            e["ev_min_speed_after_signal"] = round(min(speeds[int(FPS):]) if len(speeds) > FPS else min(speeds), 1)

        def lat(k, base="signal_on"):
            return None if e[k] is None or e[base] is None else round(e[k] - e[base], 3)
        summary = dict(
            scene=dict(map=a.map, camera=a.camera, ev=a.ev, weather=a.weather, seed=a.seed, approach_m=approach, ev_speed_kmh=a.ev_speed,
                       detector=det.info, alarm=a.alarm, debounce_frames=a.debounce, beacon_boost=not a.no_boost,
                       control=a.control, mqtt=a.mqtt if link else None, broker=("started: " + " ".join(map(str, broker.args[:2]))) if broker
                       else ("external" if link else None), require_approach=bool(a.require_approach), lead_s=a.lead_s,
                       junctions=[dict(name=j["name"], ev_tl=j["tl"].id, start_tl=j["start"].id, offset_m=round(j["offset"], 1))
                                  for j in junctions], approach_config=approach_cfg),
            events_s=e,
            latency_s=dict(signal_to_visible=lat("ev_visible"), signal_to_detection=lat("alarm"),
                           visible_to_detection=lat("alarm", "ev_visible"), signal_to_green=lat("ev_green"),
                           detection_to_green=lat("ev_green", "alarm"),
                           green_before_stop_line=None if e["ev_green"] is None or e["ev_at_stop_line"] is None
                           else round(e["ev_at_stop_line"] - e["ev_green"], 3)),
        )
        # Green before arrival per junction: + seconds of green when the EV front reaches the stop line,
        # - seconds the EV had to wait / ran the red (it ignores lights) until green came.
        per_j = {}
        for j in junctions:
            nm, ta = j["name"], jev[j["name"]]["at_stop"]
            gb = None
            if ta is not None:
                lg = light_log[nm]
                idx = next((k for k, (tt, _) in enumerate(lg) if tt >= ta), len(lg) - 1)
                if lg[idx][1] == "Green":
                    k = idx
                    while k > 0 and lg[k - 1][1] == "Green":
                        k -= 1
                    gb = round(ta - lg[k][0], 3)
                else:
                    nxt = next((tt for tt, stt in lg[idx:] if stt == "Green"), None)
                    gb = None if nxt is None else round(ta - nxt, 3)
            per_j[nm] = dict(jev[nm], offset_m=round(j["offset"], 1), green_before_arrival_s=gb,
                             request_before_arrival_s=None if ta is None or jev[nm]["request"] is None
                             else round(ta - jev[nm]["request"], 3))
        summary["junctions"] = per_j
        summary["route_vehicles_removed"] = yielded  # [t, actor id]: stopped vehicles on the EV route ("pulled over")
        if lat_rows:
            def stats(k):
                v = np.array([r[k] for r in lat_rows if r.get(k) is not None], float)
                return dict(median=round(float(np.median(v)), 2), p95=round(float(np.percentile(v, 95)), 2),
                            max=round(float(v.max()), 2)) if len(v) else None
            at = next((r for r in lat_rows if e["alarm"] is not None and r["t"] >= e["alarm"]), None)
            summary["wall_latency_ms"] = dict(detector=stats("detector_ms"), mqtt_detection_to_controller=stats("mqtt_det_ms"),
                                              controller_processing=stats("controller_ms"), mqtt_signal_to_sim=stats("mqtt_signal_ms"),
                                              at_alarm_frame=at)
        # ETA estimate vs truth (front of the EV at J1's stop line) for every frame with an estimate.
        if e["ev_at_stop_line"] is not None:
            rows = []
            for line in open(out / "frames.jsonl"):
                fr = json.loads(line)
                ev_ = ((fr["detector"].get("edge") or {}).get("ev")) or {}
                if ev_.get("eta_s") is not None and fr["t"] < e["ev_at_stop_line"]:
                    v_ = fr["ev_speed_kmh"] / 3.6
                    cv = fr["ev_dist_to_stop_m"] / v_ if v_ > 1.0 else None
                    rows.append((fr["t"], ev_["eta_s"], e["ev_at_stop_line"] - fr["t"], ev_.get("direction"), cv,
                                 ev_.get("distance_to_stop_m"), fr["ev_dist_to_stop_m"]))
            if rows:
                err = np.array([r[1] - r[2] for r in rows])
                cv_err = np.array([r[1] - r[4] for r in rows if r[4] is not None])
                d_err = np.array([r[5] - r[6] for r in rows if r[5] is not None])
                summary["eta_eval"] = dict(n=len(rows), mae_s=round(float(np.abs(err).mean()), 3),
                                           median_abs_s=round(float(np.median(np.abs(err))), 3), bias_s=round(float(err.mean()), 3),
                                           vs_constant_velocity=None if not len(cv_err) else dict(
                                               n=len(cv_err), mae_s=round(float(np.abs(cv_err).mean()), 3),
                                               median_abs_s=round(float(np.median(np.abs(cv_err))), 3)),
                                           distance_to_stop=None if not len(d_err) else dict(
                                               n=len(d_err), median_abs_m=round(float(np.median(np.abs(d_err))), 2),
                                               bias_m=round(float(d_err.mean()), 2)),
                                           at_request=next(([round(r[1], 2), round(r[2], 2)] for r in rows
                                                            if jev["J1"]["request"] is not None and r[0] >= jev["J1"]["request"]), None))
        json.dump(summary, open(out / "events.json", "w"), indent=1)
        print(json.dumps({k: summary.get(k) for k in ("latency_s", "junctions", "wall_latency_ms", "eta_eval")}, indent=1))
        return 0
    finally:
        if det is not None:
            det.close()
        if link is not None:
            link.close()
        if ctl_proc is not None:
            try:
                ctl_proc.wait(timeout=10)
            except Exception:
                ctl_proc.kill()
        if broker is not None:
            broker.terminate()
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
