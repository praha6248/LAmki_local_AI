"""Traffic-signal controller driven by MQTT messages of the LAmki edge detector (CARLA closed loop).

Each junction has a fixed-time cycle plus emergency preemption (:class:`SignalController`).
The controller process connects to the CARLA server as a second client and switches the real
``carla.TrafficLight`` actors; it learns about the emergency vehicle only from MQTT:

``lamki/<J>/detections``  (in, from the camera node of junction J, one per frame)
    ``{"frame", "t", "alarm", "ev": {"direction", "eta_s", "speed_mps", ...}, "published_unix"}``.
    The message time ``t`` is also the controller clock (simulation time). Priority is requested
    when ``alarm`` is true and (with ``--require-approach``) the emergency track is approaching.
``lamki/corridor/eta``    (out from a camera junction, in for the downstream junctions)
    ``{"source", "t", "eta_s", "speed_mps"}``: ETA of the vehicle to the camera junction's stop line.
    A downstream junction at ``offset_m`` metres after it expects the vehicle at
    ``eta_s + offset_m / speed`` and pre-empts when that is below ``--lead-s`` ("green wave").
    After the vehicle leaves the camera view the last ETA is dead-reckoned.
``lamki/<J>/cleared``     (in) the vehicle has left junction J (in the demo published by the
    simulator as a stand-in for an exit detector); the junction returns to its cycle.
``lamki/<J>/signal``      (out, after every clock step) state of junction J, with the wall-clock
    stamps used for the latency measurement (``det_published_unix``, ``det_received_unix``,
    ``applied_unix``).

Junctions are given as ``--junction NAME:EV_TL_ID:START_TL_ID:OFFSET_M:FLAGS:GROUP_IDS``; ``FLAGS``
``cam`` marks the junction that has its own detector, ``GROUP_IDS`` lists all signal heads of the
junction (comma separated). Several logical junction controllers
run in one process here, but they exchange information only over MQTT.

  ~/carla/venv/bin/python sim/carla/signal_controller.py --mqtt 127.0.0.1:18830 \\
      --junction J1:17:18:0:cam:17,18,24 --junction J2:10:21:58::10,11,21
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import time

try:
    import carla
    TLS = carla.TrafficLightState
except ImportError:  # the state machine can be imported without CARLA (tests)
    carla, TLS = None, None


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
        elif self.state == "clearing":
            self.state = "normal"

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


class Junction:
    """Priority logic of one junction on top of its :class:`SignalController`."""

    def __init__(self, name, ctrl, offset_m=0.0, camera=False, require_approach=True, lead_s=8.0,
                 default_speed=11.0, approach_frames=3):
        self.name, self.ctrl, self.offset_m, self.camera = name, ctrl, offset_m, camera
        self.require_approach, self.lead_s, self.default_speed = require_approach, lead_s, default_speed
        self.approach_frames = approach_frames
        self.ok_streak = 0
        self.requested = None      # sim time of the first priority request
        self.cleared = False
        self.eta = None            # (t_msg, eta_s at that time) of this junction's arrival estimate
        self.last_det = {}
        self.reason = ""
        self.speeds = []

    def on_detection(self, m):
        """Camera junction: decide on priority from the edge message."""
        self.last_det = m
        ev = m.get("ev") or {}
        appr = ev.get("direction") == "approaching" or ev.get("in_region")
        ok = bool(m.get("alarm")) and (appr or not self.require_approach)
        self.ok_streak = self.ok_streak + 1 if ok else 0
        if ev.get("eta_s") is not None and ev.get("direction") == "approaching":
            self.eta = (m["t"], float(ev["eta_s"]))
        if self.ok_streak >= self.approach_frames and self.requested is None and not self.cleared:
            self.requested = m["t"]
            self.reason = "alarm+approaching" if self.require_approach else "alarm"

    def on_corridor(self, m):
        """Downstream junction: arrival estimate from the upstream camera junction's ETA."""
        if self.camera or self.cleared:
            return
        # Speed: median of the recent plausible camera estimates (single estimates are noisy and drop
        # to zero when the vehicle slows inside the camera junction).
        if m.get("speed_mps") is not None and 3.0 <= m["speed_mps"] <= 30.0:
            self.speeds.append(float(m["speed_mps"]))
            self.speeds = self.speeds[-60:]
        v = float(sorted(self.speeds)[len(self.speeds) // 2]) if self.speeds else self.default_speed
        self.eta = (m["t"], float(m["eta_s"]) + self.offset_m / v)

    def eta_now(self, t):
        return None if self.eta is None else self.eta[1] - (t - self.eta[0])

    def step(self, t):
        if not self.camera and self.requested is None and not self.cleared:
            e = self.eta_now(t)
            if e is not None and e <= self.lead_s:
                self.requested, self.reason = t, f"corridor ETA {e:.1f} s <= lead {self.lead_s:.1f} s"
        if self.requested is not None and not self.cleared:
            self.ctrl.request_preempt(t)
        self.ctrl.step(t)

    def on_cleared(self, t):
        self.cleared = True
        self.ctrl.release(t)


def main() -> int:
    import paho.mqtt.client as mqtt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mqtt", default="127.0.0.1:18830")
    ap.add_argument("--junction", action="append", required=True,
                    help="NAME:EV_TL_ID:START_TL_ID:OFFSET_M:FLAGS:GROUP_IDS (repeat for a corridor)")
    ap.add_argument("--require-approach", type=int, default=1, help="priority only for approaching vehicles (b2)")
    ap.add_argument("--approach-frames", type=int, default=3, help="consecutive alarm+approach messages before priority")
    ap.add_argument("--lead-s", type=float, default=8.0, help="downstream: pre-empt when the predicted arrival is this close")
    ap.add_argument("--default-speed", type=float, default=11.0, help="downstream: speed [m/s] when the camera gives none")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--log", default=None, help="JSON Lines log of received messages and decisions")
    a = ap.parse_args()

    client = carla.Client(a.host, a.port)
    client.set_timeout(60.0)
    world = client.get_world()
    # In synchronous mode a second client has no world snapshot, so all actors are queried by id
    # (the group of signal heads is part of the junction spec for the same reason).
    specs = []
    for spec in a.junction:
        p = spec.split(":")
        group = [int(x) for x in p[5].split(",")] if len(p) > 5 and p[5] else [int(p[1]), int(p[2])]
        specs.append((p[0], int(p[1]), int(p[2]), float(p[3]) if len(p) > 3 else 0.0, len(p) > 4 and p[4] == "cam", group))
    tls = {t.id: t for t in world.get_actors(sorted({g for sp in specs for g in sp[5]}))}
    junctions = {}
    for name, ev_id, start_id, offset, cam, group in specs:
        ctrl = SignalController([tls[g] for g in group], tls[ev_id], tls[start_id])
        junctions[name] = Junction(name, ctrl, offset, cam, bool(a.require_approach), a.lead_s, a.default_speed,
                                   a.approach_frames)
    host, _, port = a.mqtt.rpartition(":")
    inbox = queue.Queue()
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="signal-controller")
    c.on_message = lambda cl, u, msg: inbox.put((time.time(), msg.topic, json.loads(msg.payload)))
    c.connect(host or "127.0.0.1", int(port))
    c.subscribe([("lamki/+/detections", 0), ("lamki/corridor/eta", 0), ("lamki/+/cleared", 1), ("lamki/ctl/stop", 1)])
    c.loop_start()
    log = open(a.log, "w") if a.log else None
    print(f"signal controller ready: {', '.join(junctions)}", flush=True)
    c.publish("lamki/ctl/ready", json.dumps({"junctions": list(junctions)}), qos=1, retain=False)
    try:
        while True:
            recv, topic, m = inbox.get()
            parts = topic.split("/")
            if topic == "lamki/ctl/stop":
                break
            if topic == "lamki/corridor/eta":
                for j in junctions.values():
                    j.on_corridor(m)
                continue
            j = junctions.get(parts[1])
            if parts[2] == "cleared":
                if j:
                    j.on_cleared(m["t"])
                continue
            if parts[2] != "detections" or j is None:
                continue
            # A detection message of a camera junction is one clock tick for every junction.
            t = m["t"]
            j.on_detection(m)
            ev = m.get("ev") or {}
            if j.requested is not None and not j.cleared and ev.get("eta_s") is not None and ev.get("direction") == "approaching":
                c.publish("lamki/corridor/eta", json.dumps({"source": j.name, "t": t, "eta_s": ev["eta_s"],
                                                            "speed_mps": ev.get("speed_mps"), "published_unix": time.time()}))
            for jj in junctions.values():
                jj.step(t)
            applied = time.time()
            for jj in junctions.values():
                out = {"frame": m["frame"], "t": t, "state": jj.ctrl.state, "sub": jj.ctrl.sub,
                       "ev_green": jj.ctrl.ev_green(), "requested": jj.requested, "reason": jj.reason,
                       "eta_s": None if jj.eta_now(t) is None else round(jj.eta_now(t), 2),
                       "det_published_unix": m.get("published_unix"), "det_received_unix": recv,
                       "applied_unix": applied, "published_unix": time.time()}
                c.publish(f"lamki/{jj.name}/signal", json.dumps(out))
            if log:
                log.write(json.dumps({"recv": recv, "topic": topic, "msg": m}) + "\n")
    finally:
        if log:
            log.close()
        c.loop_stop()
        c.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
