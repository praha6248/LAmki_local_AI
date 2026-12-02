# Closed-loop CARLA demo: MQTT, approach/ETA, green wave (night 2026-12-01/02)

Branch `feature/carla-closed-loop` (not merged to main), items **b1**, **b2** and the corridor part of **c2**.
Code: `sim/carla/` (README updated), `ev_pipeline/mqtt.py`, `ev_pipeline/approach.py`,
`training/eval_approach.py`, `tests/test_closed_loop.py` (full suite: 39 passed). Model defaults and weights
are unchanged (variant A, `tcn_lab`, threshold 0.45). Runs (video `closed_loop.mp4`, `events.json`,
`frames.jsonl`, controller and broker logs) are in `output/carla_sim/` of the worktree
`/home/natalia/Desktop/lamki/cache/wt_closedloop` (git-ignored). Summary tables: `output/carla_sim/summary_*.md|json`.

## TL;DR

* **The loop works end to end over MQTT.** Edge detector → MQTT → a separate signal-controller process
  (second CARLA client) → real CARLA traffic lights → MQTT state back to the simulator (lockstep). The MQTT path
  costs **≈0.4 ms** (p95 ≤1.5 ms) and the controller ≈0.1 ms, compared with detector inference of 15–40 ms per frame. The
  clearing phase (yellow 2 s + all-red 1 s) dominates detection→green (≈3.1 s), and **detection range
  dominates everything**.
* **The detector is the bottleneck, not the loop.** With the default lights alarm the variant A detector
  fires late or not at all on the CARLA approach view: with the pole camera only **6 of 15** default runs alarmed before the stop line, and green came before arrival in **1 of 6** (median −2.4 s, i.e. late; the two old `ego`-camera runs: 2/2 alarmed, one of them a false alarm before the beacons were on). Day / rain on the main junction were all missed; night runs alarm about 8 m before the line. With an 80 m approach in rain the loop gave **+2.3 s** of green; `--alarm any` is no better (4/9 detected, 1/4 green in time).
* **b2 (direction / ETA)** from track boxes only (no model). carla_500, 240 clips, ground-truth boxes with 3 % jitter:
  3-class direction accuracy **0.70**, "approaching" precision **0.77** / recall **0.80** (oncoming 0.90).
  ETA to a stop line 10 m ahead: median error **0.48 s** (0.30 s when the true ETA < 2 s, 0.86 s at 2–4 s,
  2.2 s at 4–8 s). In the closed loop with real tracker boxes: median ETA error per run 0.13 s (mostly the last 1–2 s before the line, because detection is late), distance to the stop line ±1.8 m.
* **Corridor (c2):** J2 (58 m after J1, no camera) is pre-empted from J1's MQTT ETA. In the 3 runs with a J1 detection J2 had green **5.3–10.0 s** before the EV arrived; J1 had 0.7–5.3 s.
* Town10HD has only **2-junction** straight corridors. Loading another map was not possible (the shared server
  is used by other sessions; the map reload was blocked by my permission check). So the corridor has 2 junctions, not 3.

## What was built

| Piece | File | Notes |
|---|---|---|
| MQTT publisher | `ev_pipeline/mqtt.py` | paho-mqtt (lazy import). Every frame goes to `<topic>` (QoS 0, same schema as the JSON metadata + `published_unix`), alarm changes go to `<topic>/alert` (QoS 1, retained). `python -m ev_pipeline video.mp4 --mqtt-address host:1883` now also works with the **Python backend** (before, only DL Streamer had `--mqtt-*`). |
| Broker | `sim/carla/mqtt_broker.py` | **No mosquitto on the machine and no sudo**, so I wrote a minimal MQTT 3.1.1 broker on the standard library (CONNECT, PUBLISH QoS 0/1, retained, SUBSCRIBE with `+`/`#`, PING). `closed_loop.py` starts mosquitto if it is installed, else this broker. Clients are plain paho, so they work with mosquitto unchanged. paho-mqtt 2.2.0 was installed into `.venv` (uv) and `~/carla/venv` (pip). |
| Edge node | `sim/carla/detector_worker.py` (`edge` header) | Debounce (3 frames), approach/ETA per track, one message per frame on `lamki/J1/detections`: `alarm`, `ev.direction`, `ev.eta_s`, `ev.speed_mps`, `ev.distance_to_stop_m`, detector ms. |
| Signal controller | `sim/carla/signal_controller.py` | Separate process with its own CARLA client. It learns about the EV only from MQTT. Priority needs alarm **and** an approaching track (3 consecutive messages, `--require-approach 1`). Fixed cycle 8 s green / 2 s yellow / 1 s all-red, preemption = yellow → all-red → EV green, release on `lamki/J/cleared`. Publishes `lamki/J/signal` with wall-clock stamps after each step. |
| Green wave | same | The camera junction publishes `lamki/corridor/eta` (ETA to its stop line, speed). A downstream junction at `offset_m` expects the EV at `eta + offset/v` (v = median of recent camera speed estimates, 11 m/s default) and pre-empts when that is ≤ `--lead-s` (8 s). After the EV leaves the camera view the ETA is dead-reckoned. |
| Approach / ETA | `ev_pipeline/approach.py` | See b2. |
| Simulation | `sim/carla/closed_loop.py` | `--control mqtt` (default; `inproc` keeps the old path), `--corridor N`, `--camera pole` (new static camera at the junction looking up the EV approach at dashcam height 1.6 m, 6 m past the stop line), `--ev-driver pursuit`, per-junction `green_before_arrival_s`, wall-clock latency stats, ETA evaluation against the simulator truth. |
| Run summary | `sim/carla/summarize_runs.py` | Markdown/JSON tables over run directories. |

Fixes and decisions made on the way (for the user to review):

* **Camera placement.** The original dashcam (car waiting across the junction) sits about 45 m behind the EV's stop line
  in Town10HD. The EV is tiny until it is almost at the line, and the first test detected it 0.07 s before
  arrival. I added `--camera pole` (in the training domain: the view of a car that has just crossed the junction)
  and used it for all main runs. Two `ego` runs are kept as a baseline.
* **EV driver.** Traffic Manager in CARLA 1.0 ignored `set_path` and turned at J1, and it also slowed to about 20 km/h in the
  junction. The EV is now driven by a small pure-pursuit controller on the straight waypoint route (`--ev-driver pursuit`).
  It still ignores red lights, as before, and brakes for vehicles in its lane. Background traffic is no longer spawned
  on the EV route. A vehicle standing on the route ahead of the EV for > 1 s is removed ("pulls over"); every
  removal is logged in `events.json` (`route_vehicles_removed`). In the reported runs the count was 0 (the spawn exclusion was enough).
* **Actor location before the first tick is (0,0,0)** in CARLA. The old code used it for the spawn-exclusion
  check (`ev_wp0`) and I first used it for the route. Both now use the spawn waypoint.
* The second CARLA client (controller) has no world snapshot in synchronous mode. Traffic lights are therefore queried by
  id, and the junction's signal-head group is passed on the command line.
* GT "EV at stop line" is now the **front bumper** crossing the line (before: the vehicle origin, ≈2.5 m later), so the
  stop-line times are ≈0.2 s earlier than in the first committed runs (`day_ambulance`, `night_police`).
* A transient Traffic Manager port bind error hit every other run in the first corridor batch. Batches now retry once
  after 30 s.

## b1: closed loop, latency chain

Setup: Town10HD, `--camera pole`, EV desired speed 45 km/h from 110 m (junction EV light 17, the only junction with a
110 m straight approach; seeds 2–3 with `--approach-m 80` land on junction 12), beacons on at t = 2 s,
debounce 3 frames, 30 s per run, 25 background vehicles. "Green before" > 0 means the EV approach was green that many
seconds before the EV front reached the stop line. "missed" means no alarm before the stop line.

### Default alarm (`--alarm lights`)

| run | weather | EV | signal→visible | visible→alarm | alarm→green | green before J1 [s] | ETA med err [s] | ETA at request (est/true) | det ms | MQTT ms (p95) | ctrl ms | removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b1_a80_s2_clear_firetruck | clear | firetruck | 0.0 | 6.8 | 3.1 | -2.7 | 0.24 | 0.0 / 0.3 | 16 | 0.40 (0.50) | 0.09 | 0 |
| b1_a80_s2_night_police | night | police | 0.0 | missed | — | -14.3 (cycle) | — | — | 14 | 0.39 (0.49) | 0.09 | 0 |
| b1_a80_s2_rain_ambulance | rain | ambulance | 0.0 | 0.9 | 3.1 | 2.3 | 0.50 | 4.7 / 5.3 | 14 | 0.41 (0.51) | 0.10 | 0 |
| b1_a80_s3_clear_ambulance | clear | ambulance | 0.0 | missed | — | -13.7 (cycle) | — | — | 14 | 0.39 (0.48) | 0.08 | 0 |
| b1_a80_s3_night_firetruck | night | firetruck | 0.0 | 6.5 | 3.1 | -2.4 | 0.08 | 0.7 / 0.7 | 14 | 0.38 (0.46) | 0.07 | 0 |
| b1_a80_s3_rain_police | rain | police | 0.0 | missed | — | -14.3 (cycle) | — | — | 13 | 0.38 (0.47) | 0.07 | 0 |
| b1_ego_s1_clear_ambulance | clear | ambulance | 4.4 | 3.1 | 1.6 | -0.2 | 22.14 | 0.0 / 0.5 | 19 | 0.43 (0.64) | 0.10 | 0 |
| b1_ego_s2_night_police | night | police | 5.0 | -6.3 | 3.1 | 6.3 | 7.50 | 0.0 / 9.3 | 14 | 0.35 (0.46) | 0.09 | 0 |
| b1_pole_s1_clear_ambulance | clear | ambulance | 0.9 | missed | — | — | — | — | 39 | 0.51 (1.47) | 0.10 | 0 |
| b1_pole_s1_night_firetruck | night | firetruck | 0.0 | 9.1 | 3.1 | -2.4 | 0.12 | 0.7 / 0.6 | 19 | 0.41 (0.76) | 0.10 | 0 |
| b1_pole_s1_rain_police | rain | police | 2.1 | missed | — | — | — | — | 25 | 0.46 (1.01) | 0.10 | 0 |
| b1_pole_s2_clear_ambulance | clear | ambulance | 0.9 | missed | — | — | — | — | 22 | 0.44 (0.70) | 0.10 | 0 |
| b1_pole_s2_night_firetruck | night | firetruck | 0.0 | 9.0 | 3.1 | -2.4 | 0.13 | 0.4 / 0.7 | 15 | 0.41 (0.54) | 0.10 | 0 |
| b1_pole_s2_rain_police | rain | police | 2.1 | missed | — | — | — | — | 17 | 0.42 (0.66) | 0.09 | 0 |
| b1_pole_s3_clear_ambulance | clear | ambulance | 0.9 | missed | — | — | — | — | 19 | 0.40 (0.52) | 0.10 | 0 |
| b1_pole_s3_night_firetruck | night | firetruck | 0.0 | 9.1 | 3.3 | -2.6 | 0.09 | 0.4 / 0.4 | 16 | 0.40 (0.58) | 0.10 | 0 |
| b1_pole_s3_rain_police | rain | police | 2.1 | missed | — | — | — | — | 18 | 0.45 (0.67) | 0.10 | 0 |

(cycle) = no priority request at that junction: the value comes from the normal signal cycle.
Runs 17, detected before the stop line 8, J1 green before arrival: median -2.4 s, positive in 2/8.

### `--alarm any` (vehicle-type **or** lights alarm, still gated by "approaching")

| run | weather | EV | signal→visible | visible→alarm | alarm→green | green before J1 [s] | ETA med err [s] | ETA at request (est/true) | det ms | MQTT ms (p95) | ctrl ms | removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b1any_a80_s2_clear_firetruck | clear | firetruck | 0.0 | 6.7 | 3.1 | -2.6 | 0.27 | 0.0 / 0.4 | 19 | 0.43 (0.54) | 0.10 | 0 |
| b1any_a80_s2_night_police | night | police | 0.0 | missed | — | -14.3 (cycle) | — | — | 14 | 0.37 (0.46) | 0.07 | 0 |
| b1any_a80_s2_rain_ambulance | rain | ambulance | 0.0 | 1.1 | 3.1 | 2.1 | 0.36 | 5.6 / 5.2 | 17 | 0.44 (0.53) | 0.10 | 0 |
| b1any_a80_s3_clear_ambulance | clear | ambulance | 0.0 | missed | — | -13.7 (cycle) | — | — | 14 | 0.40 (0.48) | 0.08 | 0 |
| b1any_a80_s3_night_firetruck | night | firetruck | 0.0 | 6.4 | 3.1 | -2.3 | 0.07 | 0.8 / 0.7 | 14 | 0.40 (0.50) | 0.08 | 0 |
| b1any_a80_s3_rain_police | rain | police | 0.0 | missed | — | -14.3 (cycle) | — | — | 13 | 0.39 (0.46) | 0.07 | 0 |
| b1any_pole_s1_clear_ambulance | clear | ambulance | 0.9 | missed | — | — | — | — | 18 | 0.42 (0.52) | 0.10 | 0 |
| b1any_pole_s1_night_firetruck | night | firetruck | 0.0 | 8.6 | 3.5 | -2.3 | 0.12 | 1.7 / 0.7 | 16 | 0.41 (0.49) | 0.10 | 0 |
| b1any_pole_s1_rain_police | rain | police | 2.1 | missed | — | — | — | — | 18 | 0.44 (0.52) | 0.10 | 0 |

(cycle) = no priority request at that junction: the value comes from the normal signal cycle.
Runs 9, detected before the stop line 4, J1 green before arrival: median -2.3 s, positive in 1/4.

### Negative runs (EV beacons never switched on): false preemptions

| run | alarm | EV (beacons off) | priority request | note |
|---|---|---|---|---|
| neg_any_s1_clear_ambulance | any | ambulance | none | |
| neg_lights_s1_clear_ambulance | lights | ambulance | none | |
| neg_any_s2_night_police | any | police | none | junction 12 |
| neg_lights_s2_night_police | lights | police | none | junction 12 |
| neg_any_s3_rain_firetruck | any | firetruck | **t = 9.6 s** | lights alarm on the unlit firetruck, but only 4 m *after* its stop line (box 361 px): no effect on the EV approach, yet a false alarm |
| neg_lights_s3_rain_firetruck | lights | firetruck | **t = 9.6 s** | same |

No false preemption came from civilian traffic in these 6 runs (25 background vehicles each). The vehicle-type alarm
(`any`) behaved the same as `lights` here, because approach gating plus the debounce kept it quiet. The one false alarm is the
red unlit fire truck at close range. Earlier, the old `ego` camera at night (`b1_ego_s2_night_police`) raised an alarm at
t = 0.7 s, before the beacons were on, on some other vehicle. That run's "green 6.3 s before" is therefore accidental.

### Latency chain (where the time goes)

Simulation time (synchronous, 30 fps; the detector does not slow the simulated world):

| step | typical value | comment |
|---|---|---|
| beacon on → EV visible (box ≥ 16 px) | 0–2 s | the EV is visible from 80–110 m with the pole camera |
| visible → alarm (debounced) | 0.9–9 s, often never | detector (see table); alarm mostly at 8–15 m from the stop line, box 130–200 px wide; the hits at 50 m (cloudy, box 29 px) and with an 80 m approach in rain gave positive green |
| alarm → priority request | +1–3 frames | controller requires 3 consecutive "alarm & approaching" messages |
| request → EV green | 3.1 s | yellow 2 s + all-red 1 s (fixed clearing; 0.2 s if the EV approach was already green) |

Wall clock (medians over 41 runs): detector **14.5 ms**/frame (max run median 39 ms, shared GPU), MQTT detector →
controller **0.40 ms** (p95 ≤ 1.5 ms), controller step 0.09 ms, MQTT controller → simulator 0.28 ms. On a real edge device
these add ≈15 ms + ≈1 ms per decision to the simulated chain, which is negligible next to the 3 s of clearing. The mini
broker on localhost is the best case; mosquitto on a LAN would add single milliseconds.

## b2: approach direction and ETA

Method (`ev_pipeline/approach.py`, no learning): per track, a 1 s window of boxes.
`k = d ln(h)/dt` (box height) averaged with `d ln(y_bottom − y_horizon)/dt` is the inverse time to contact with
the camera plane, moved from the window centre to the current frame. A configurable stop line (image row or polygon) gives
`ETA = TTC · (1 − g/g_sl)` with `g = y_bottom − y_horizon`. With focal length and camera height it also gives
distance and speed. Direction: approaching if `k > 0.04/s` and the track is not "crossing" (lateral motion > 0.6 box
heights/s **and** > 6× the expansion rate; a head-on vehicle in the next lane has a ratio ≈2). The controller gives
priority only to approaching tracks.

Evaluation `training/eval_approach.py` on carla_500 (240 clips with `ev_track` + per-frame JSONL). GT direction comes from
the range rate along the camera axis (|dZ/dt| > 1.5 m/s). GT ETA is the time the interpolated range reaches a
virtual stop line 10 m / 20 m ahead of the camera, scored when the estimator says approaching. Inputs are the EV's
ground-truth track boxes (a perfect tracker), with and without Gaussian jitter of 3 % box height.

| Boxes | 3-class acc | approach P / R | oncoming | crossing L / R | ETA@10 m median abs [s] (0–2 / 2–4 / 4–8 s) | ETA@20 m median abs [s] | speed median abs err |
|---|---|---|---|---|---|---|---|
| exact | 0.725 | 0.79 / 0.79 | 0.92 | 0.78 / 0.83 | 0.46 (0.28 / 0.79 / 1.94) | 0.46 | 1.4 m/s |
| 3 % jitter | 0.699 | 0.77 / 0.79 | 0.90 | 0.75 / 0.82 | 0.48 (0.30 / 0.86 / 2.24) | 0.50 | 1.5 m/s |

The crossing rule matters (3 % jitter, direction only):

| cross_ratio | min_rate | acc | P / R approaching | cross L / R | oncoming |
|---|---|---|---|---|---|
| off | 0.04 | 0.651 | 0.67 / 0.88 | 0.65 / 0.54 | 0.94 |
| 3 | 0.04 | 0.690 | 0.79 / 0.75 | 0.75 / 0.84 | 0.89 |
| 4 | 0.04 | 0.693 | 0.78 / 0.77 | 0.76 / 0.83 | 0.90 |
| **6 (default)** | 0.04 | 0.699 | 0.77 / 0.80 | 0.76 / 0.82 | 0.92 |
| 4 | 0.08 | 0.727 | 0.81 / 0.73 | 0.76 / 0.84 | 0.86 |

Notes: undoing the barrel lens of carla_500 on the box corners made results *worse* (acc 0.68–0.71, ETA bias
−0.5 s). The corner-only undistortion is probably too crude, so the raw boxes are the headline. Errors grow with the ETA
because the expansion of a far, small box is a few pixels per second. The 4–8 s ETAs are only good to about ±2 s.
"waiting_at_light" 0.89–0.99, "parked" 0.83 (the ego is often moving, so a parked EV is "approaching" relative to the
camera; the GT counts that as approaching, the estimator mostly does too).

Closed loop (real tracker boxes, pole camera, ETA to J1's stop line vs the simulator):

Over the 13 pole-camera runs with an ETA estimate, the median absolute ETA error vs the actual arrival at J1 has a
per-run median of **0.13 s** (range 0.07–0.58 s), 0.13 s vs constant-velocity ETA, distance-to-stop median error 1.8 m.
Caveat: the EV track is chosen only after a detector alarm candidate exists, so most scored frames are the last 1–2 s
before the line. ETA at the priority request (estimate / truth) is in the tables: 4.7 / 5.3 s and 5.6 / 5.2 s in the
two early detections. Wrong-track cases (`b1_ego_s2_night_police`: 0.0 / 9.3) come from false alarms on another vehicle.

## c2: corridor / green wave (2 junctions)

J1 light 17 (camera) → J2 light 10, 58 m downstream along the EV route. J2 has no detector; it acts only on
`lamki/corridor/eta`. `--lead-s 8` (also 5).

| run | weather | EV | signal→visible | visible→alarm | alarm→green | green before J1 [s] | green before J2 [s] | ETA med err [s] | ETA at request (est/true) | det ms | MQTT ms (p95) | ctrl ms | removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c2_s1_cloudy_ambulance_lead5 | cloudy | ambulance | 0.9 | 3.8 | 3.2 | 1.0 | 5.3 | 0.58 | 9.7 / 4.0 | 18 | 0.44 (0.52) | 0.11 | 0 |
| c2_s1_cloudy_ambulance_lead8 | cloudy | ambulance | 0.9 | missed | — | -22.2 (cycle) | 5.6 (cycle) | — | — | 14 | 0.37 (0.49) | 0.09 | 0 |
| c2_s3_rain_firetruck_lead8 | rain | firetruck | 0.0 | 8.9 | 0.2 | 0.7 | 5.6 | 0.07 | 0.8 / 0.8 | 19 | 0.44 (0.52) | 0.11 | 0 |
| c2_s4_dusk_ambulance_lead8 | dusk | ambulance | 0.9 | -0.6 | 3.3 | 5.3 | 10.0 | 0.34 | 0.3 / 8.3 | 13 | 0.36 (0.45) | 0.08 | 0 |

(cycle) = no priority request at that junction: the value comes from the normal signal cycle.
Runs 4, detected before the stop line 3, J1 green before arrival: median 1.0 s, positive in 3/3.

J2's green (pre-empted only from MQTT) came **5.3–10.0 s before the EV arrived** in all three runs with a J1 detection,
even when J1 itself was only just in time (0.7–1.0 s). The 58 m between the junctions plus the ETA hand-over gives the
downstream junction the lead time the camera junction lacks. In the missed run neither junction was requested (the J2 green
was the normal cycle). `lead 5` vs `lead 8`: with late detections both trigger immediately; in the dusk run (alarm
before the EV was "visible" by the 16 px rule, ETA at the request 0.3 s estimated vs 8.3 s true, probably an alarm on another vehicle first) J2 was pre-empted 13 s before arrival, which wastes cross-street green but is safe.

## Decisions / open points for the user

1. **Detection range is what blocks a useful demo.** With 3 s of clearing, the alarm must come ≥ 3–5 s
   (≈40–60 m at 45 km/h) before the stop line. The variant A lights alarm mostly fires at 8–15 m on this camera
   (box ≈130–200 px wide) or not at all in clear / rain daylight. Options: tune the CARLA beacon glow or
   camera, or use this closed loop as an end-to-end benchmark for new models (`--factory`). I did not touch thresholds or weights.
2. `--alarm any` (type alarm) with approach gating: see the negative runs above for the false-preemption cost.
3. Corridor needs ≥3 junctions on another map (Town05/Town03 likely). Loading a map on the shared server was not done.
4. The release ("EV cleared junction") is still simulator truth published over MQTT, a stand-in for an exit
   detector or a timeout. A timeout fallback in the controller is a small follow-up.
5. The minimal broker is for the demo only (no auth, QoS ≤1). For a deployment use mosquitto; nothing else changes.
6. Runs are not bit-exact: the same seed with lead 8 vs lead 5 (c2 s1 cloudy) once missed and once detected. The detector
   runs on the shared GPU/NPU, and background-traffic timing differs slightly.

## Missing / not done

* c2 runs for seed 2 (night, police, lead 8 and lead 5) failed 4× with a CARLA Traffic Manager "bind error" (also with
  another TM port). Not resolved, so the corridor has 4 runs instead of 6, and there is no night corridor run.
* Corridor with 3 junctions: not possible on Town10HD (only 2 on a straight route); another map not loaded.
* ETA-based *timing* of J1 itself (pre-empt as soon as ETA < clearing + margin) is implicit: J1 requests at the first
  alarm, because the alarm is always late.
* Not exposed in the detector's `track_debug` (the estimator runs in the edge worker / could run in the app); no GUI.
* **CARLA server still running (PID 740872).** I was asked to stop it after my runs, but my session's permission
  check blocked `run_batch.stop_server()`. Please stop it yourself (it holds ≈11 GB VRAM that `night-omniverse-queued` waits for).
