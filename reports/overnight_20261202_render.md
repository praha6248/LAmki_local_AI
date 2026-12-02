# Synthetic beacon close-ups: Blender (d2) and Omniverse / OpenUSD (e1), night 2026-12-01/02

Code: `sim/blender/` (README), `sim/omniverse/` (README). Data: `dataset_syntetyczny/blender_v1/`
(80 clips, 631 MB; linear passes in `_passes/`, 9.2 GB). Raw results:
`reports/overnight_20261202_render/` (feature comparison JSON, `evaluate_carla` JSONs, contact sheet,
the job scripts). Model defaults and weights are unchanged. All evaluations use the default `tcn_lab`.

> **Update 2026-12-02 07:30 (main session, after review).** Read the sections below with these corrections:
> * **The `blender_v1` twins are not pixel-identical.** `compose.py` drew the look (exposure, haze, bloom,
>   noise) separately for the lights-off variant, so `_off` differs from `_a` in global brightness and contrast
>   (e.g. mean 127 vs 149, contrast 59 vs 36). The appearance-shortcut finding still holds (the default model
>   alarms on lights-off clips), but the pairs were not a clean beacon-only test. Fixed in `c0daa0c`: the
>   `_off` twin shares the look of `_a`; re-composed as `dataset_syntetyczny/blender_v2` (same passes).
> * **Lamp gain was raised, not lowered**, in v2 (night 0.25–0.9, day 2–6): the user found the v1 beacons
>   not visible. The over-strong flicker noted in "What is too strong" therefore still applies.
> * **Photographic mode** (`76315da`): HDR panorama as light and background, a ground plane that re-projects
>   the photo and catches the shadow and beacon glow, and a textured glTF ambulance (CC BY) with lamp passes.
>   This addresses "Detection gap" in the next steps. First set: `dataset_syntetyczny/blender_photo_v1`.
> * **Omniverse ran** after the CARLA server was stopped at 06:12. The first batch wrote no MP4s, so
>   Codex built a photographic pilot instead (`dataset_syntetyczny/omniverse_foto/pilot_sprinter`). On its
>   off / weak / strong flash twins, `tcn_lab` alarms in 73 / 73 / 73 % of frames, `tcn2d_grid` in 0 / 0 / 78 %.
> * Training on the `blender_v2` twins (`tcn_v4`, `tcn2d_v4band`) did not remove the shortcut from the
>   single-stream model (lights-off false alarms on 12 of 14 extra real clips).

## TL;DR

* **Pipeline works end to end.** It uses Blender 5.3 (EEVEE, headless), procedural vehicles and five linear
  passes per frame: the scene with the beacons off, plus one pass per lamp group `g0..g3`. Clips are composed
  from these passes, so every scene yields **matched clips that differ only in the beacon light**:
  * lights on with a global shutter;
  * lights on with a rolling shutter and LED PWM;
  * lights off;
  * an amber / hazard / indicator negative, or the lights switching on.

  80 clips in the CARLA JSONL / manifest format; `extract_tracks --carla`, `build_sequences extract` and
  `evaluate_carla` run on them unchanged.
* **The matched pairs give the clearest evidence so far of the appearance shortcut.** In 12 of 24 scenes the
  default model raised an alarm on a lights-on clip. In **6 of those 12, the pixel-identical lights-off twin
  also raised an alarm**, and in 1 more scene only the lights-off clip did. In seq 4 the alarm fraction is
  0.89 with lights on and 0.89 with lights off. False-alarm rate on lights-off Blender clips: **37 %**
  (11/30). It is 42 % where the vehicle is tracked in ≥ 30 % of frames. Small sample, but no other data
  source isolates the beacon this cleanly.
* **Blender flicker: usable for light-stream pretraining? Partly — not better than CARLA yet.**
  * A logistic model on flash/flicker descriptors (no embedding) trained on Blender separates real
    lights-on from lights-off windows at **AUC 0.79**. Trained on CARLA it reaches 0.90.
  * Rolling-shutter Blender clips transfer best (**0.86**).
  * In the reverse direction, a model trained on real data recognises Blender flicker at AUC 0.97–0.99.
  * So Blender flicker has the right *sign* and shape, but it is **too strong and too clean**: in-domain AUC
    is ≈ 1.0, and chroma-flicker magnitudes are ~3× real (KS 0.3–0.55).
* **The one place Blender beats CARLA is amber.** A model trained on Blender amber negatives separates real
  emergency beacons from real amber warning vehicles at AUC **0.67**. Every other source gives 0.50–0.51,
  including CARLA (0.50) and real lights-off data (0.51).
* **Weak spot: detection.** YOLO11n (PyTorch, conf 0.2, `extract_tracks`) tracks the primitive vehicles in
  only 41 % of frames on average. The fine-tuned INT8 runtime detector does better: it alarmed on seq 24,
  where `extract_tracks` found no track at all. End-to-end recall on lights-on clips is 0.44 (train 0.47,
  valid 0.40, test 0.38) and localisation recall is low, so the E2E numbers say more about detection than
  about flicker.
* **e1 (Omniverse)** was not run on the GPU tonight (CARLA held the VRAM).
  * The USD assets are exported.
  * Isaac Sim 6.2 is installed.
  * The Replicator script was fixed on main. The version pushed at 23:24 would have crashed after the first
    clip and written labels the training tools ignore.
  * `night-omniverse-queued` is still waiting for ≥ 10 GB of free VRAM; at 01:50 the GPU used 10.0 / 16.3 GB.

## d2 — Blender pipeline

**Install:** Blender **5.3.0** was already installed as the official snap (Blender Foundation, rev 7998;
451 MB download, 1.3 GB on disk), so nothing was installed. No external assets: every vehicle, the street
and the buildings are built from primitives in `vehicles.py`, so there are no licences to record.

**Scene and vehicles** (`vehicles.py`, `render_passes.py`):
* Vehicles: ambulance van (battenburg-like checker livery), police sedan, police van and fire truck, plus
  civilian sedans / SUVs.
* Lamp units are emissive boxes with a point light each, named `lamp_<group>_<part>_<k>`. Groups:
  * `g0` / `g1`: left / right half of the roof bar, plus the rear upper corners on vans and trucks;
  * `g2` / `g3`: left / right low lamps (grille and corners), which double as turn indicators.
* Four scenarios:
  * follow: 3.5–14 m;
  * oncoming: ends 4–8 m away;
  * parked: the ego car passes and ends 3–7 m away;
  * crossing: 6–12 m.
* Five times of day: day, overcast, dusk, night, wet night.
* Camera: FOV 80–110°, 1.35 m high, smooth (AR(1)) shake, EEVEE motion blur.
* Seq 1–3 were rendered before the close-up ranges were tightened, so they are farther away.
* Median EV width per sequence is 150–480 px for most of them. The oncoming scenes and seq 1 / 20 are
  smaller (43–79 px median).

**Passes, then compose** (`compose.py`). Light transport is linear, so a frame with any beacon is
`base + Σ gain·colour_g·drive_g(row)·pass_g`. This yields any colour, pattern, PWM and exposure from one
render:
* **Patterns** (`patterns.py`): PL triple-burst L/R alternation, UK double flash, DE rotating, US red/blue
  quad, FR slow, amber warning beacon, hazards, left / right indicators.
* **Exposure:** the drive is the pattern × LED PWM (0/200/400/600/1000 Hz, duty 0.35–0.8), integrated over
  the exposure window of each pixel row. A global shutter uses one window per frame. A rolling shutter shifts
  the window by a readout of 12–30 ms over the frame, with a short exposure (day 1/4000–1/800 s), so PWM
  bands appear.
* **Look:** multi-scale bloom (EEVEE Next has none), optional haze, filmic curve and sensor noise. Output is
  MPEG-4 written by OpenCV, because there is no ffmpeg on PATH.

**Rendering:**
* Speed: EEVEE takes ≈ 0.25 s per pass at 1280×720 with 8 samples, using about 0.5 GB of VRAM next to
  CARLA, so 2–4 min per 180-frame sequence. EEVEE ray tracing (mirror-like wet roads) was 8× slower and is
  off by default (`--raytracing`).
* Output format: OpenEXR was not usable because the venv's OpenCV is built without it, and installing the
  `OpenEXR` package was denied. Passes are therefore Radiance `.hdr` (linear RGBE, about 1 % precision),
  which is plenty here.
* Timing: render 01:19 (24 sequences, ~70 min), compose 21 min with 3 workers, tracks + features 3 min,
  `evaluate_carla` 3.5 min.

**Labels** follow `carla_500`. The EV carries `cls` (`karetki` / `policja` / `straz_pozarna`),
`emergency`, `lights_active` (signal state), `warning_light`, `lamp_state` and `lamps`. Each visible lamp
unit has `part`, `group`, `xyxy_norm` and `emitting`; visibility is checked by a ray cast. Amber, hazards
and indicators are `lights_active: false`. Splits go by sequence (`seed % 5`), so matched clips never cross
splits. Extra manifest columns: `pattern`, `rolling_shutter_ms`, `exposure_ms`, `pwm_hz`, `seq`.

| split | on (global) | on (rolling) | off parked | off driving | amber / hazards / indicator | switch on |
|---|---:|---:|---:|---:|---:|---:|
| train | 15 | 15 | 6 | 9 | 2 / 1 / 1 | 1 |
| valid | 5 | 5 | 2 | 3 | 0 / 0 / 1 | 1 |
| test | 4 | 4 | 2 | 2 | 0 / 1 / 0 | 0 |

Visual check: `reports/overnight_20261202_render/contact_sheet.jpg` (12 clips). Beacons, bloom,
reflections on wet asphalt and night street lights look plausible. The vehicles are clearly toy-like next
to real ones.

**Bugs found and fixed during the night:**
* Per-frame white camera jitter smeared every frame.
* An oncoming civilian car could drive through an EV in the opposite lane (seq 4, re-rendered after the
  fix).
* The `compose.py` that went to main at 23:24 marked civilian cars as `lights_active` and called the
  missing ffmpeg. It was rewritten.

## d2 — Flicker features: Blender vs CARLA vs real

`sim/blender/compare_flicker.py` uses windows of 16 samples at 15 FPS with the 12-D extended flash features
and the 96-D flicker grid (`--extended-flash --flicker-grid`).
* **Real windows** come from the assembled `cache/night/grid/seq` (emergency types, video sources only). Real
  train has no lights-off emergency windows: all of its light-0 emergency windows are type 3, i.e. amber
  warning vehicles. So the comparison uses two real sets:
  * `real`: lights on (2995 windows) vs off (158 windows, 4 clips);
  * `real_amber`: the same lights-on windows vs amber warning vehicles (275).
* **Synthetic windows** are labelled like `add_carla`: Blender 700 on / 299 off windows; CARLA 738 on /
  2347 off windows.

Descriptors per window: mean, temporal std and mean |Δ| of each flash feature, plus grid
frame-vs-previous-frame difference and temporal std per channel (V, blue, red).

**Transfer** (logistic regression on all descriptors, ROC-AUC on the target):

| trained on | → real on/off | → real on/amber | → CARLA | in-domain (5-fold) |
|---|---:|---:|---:|---:|
| Blender, all | 0.79 | 0.66 | 0.82 | 1.00 |
| Blender, global shutter only | 0.74 | 0.69 | 0.84 | 0.99 |
| Blender, rolling shutter only | **0.86** | 0.59 | 0.85 | 1.00 |
| Blender on vs amber / indicators | 0.73 | **0.67** | 0.62 | 1.00 |
| CARLA | **0.90** | 0.50 | — | 0.86 |
| real (all splits) | — | 0.51 | 0.82 | 0.85 |
| real → Blender | 0.97 (all) / 0.99 (plain off) | | | |

**Selected descriptors** (median on / median off, AUC on vs off; KS = distance of the lights-on
distribution to real lights-on):

| descriptor | real | CARLA | Blender | KS CARLA | KS Blender |
|---|---|---|---|---:|---:|
| blue share, temporal std | .0043 / 0 · 0.77 | .0011 / 0 · 0.74 | .0048 / 0 · 0.99 | 0.26 | 0.21 |
| left–right signal, temporal std | .0078 / 0 · 0.80 | .0158 / 0 · 0.82 | .0111 / 0 · 0.91 | 0.19 | 0.26 |
| blown share, temporal std | .0028 / .0062 · 0.47 | .0002 / 0 · 0.65 | .0045 / 0 · 0.91 | 0.49 | 0.25 |
| grid blue, |frame − previous| mean | .0063 / .0019 · 0.78 | .0089 / .0031 · 0.81 | .0198 / .0047 · 0.89 | 0.32 | 0.43 |
| grid blue, |frame − previous| max | .0138 / .0035 · 0.79 | .0210 / .0056 · 0.89 | .0431 / .0086 · 0.92 | 0.37 | 0.37 |
| grid red, |frame − previous| mean | .0067 / .0023 · 0.77 | .0112 / .0033 · 0.83 | .0155 / .0049 · 0.88 | 0.29 | 0.38 |
| grid V, temporal std | .0263 / .0333 · 0.41 | .0330 / .0243 · 0.64 | .0199 / .0098 · 0.75 | 0.20 | 0.16 |

Reading:
1. **What matches real:** the threshold-based flash statistics (blue-share flicker, blown-core flicker) are
   closer to real than CARLA's are (KS 0.21 vs 0.26, 0.25 vs 0.49). Blender's saturated LED cores and halos
   behave more like the real ones than CARLA's painted glow.
2. **What is too strong:** the flicker-grid chroma difference is 2–3× larger than real. The lamp gain range
   (day 0.6–2.5) is too hot and the scenes have no clutter, so Blender lights-off windows are very quiet. In
   real lights-off windows, brightness changes caused by traffic, reflections and auto-exposure are larger
   than in lights-on windows (V-grid AUC 0.41); Blender has none of that. In-domain AUC ≈ 1.0 means the task
   is too easy to teach robustness.
3. **What to change for v2:**
   * lower the lamp gain (day ≈ 0.2–1.0);
   * add non-beacon temporal clutter in off clips: auto-exposure steps, passing headlights, shadow
     sweeps, specular glints;
   * render many more amber negatives (the only domain that gives any on-vs-amber signal);
   * keep the rolling-shutter variants (best transfer).

## d2 — End-to-end evaluation of the default model (`training.evaluate_carla`, `tcn_lab`)

| split | lights-on recall | lights-off false alarm | notes |
|---|---:|---:|---|
| train (24 seq-variants) | 0.47 (n 30) | 0.37 (n 19) | amber 2/2 alarmed, hazards 0/1, indicator 0/1 |
| valid | 0.40 (n 10) | 0.33 (n 6) | indicator 1/1 alarmed |
| test | 0.38 (n 8) | 0.40 (n 5) | hazards 1/1 alarmed |

* **Rolling shutter vs global shutter:** 0.53 vs 0.40 alarm rate on train, equal on valid, 0.50 vs 0.25 on
  test.
* **Localisation recall** (IoU 0.3 against the EV box) is 0.01–0.27, because the toy vehicles are often
  not detected or are boxed poorly.
* **Matched-pair table:** printed per sequence in the session log; the per-clip data is in the JSONs above.

| scenes (24) | lights-on alarm and lights-off alarm | lights-on only | lights-off only | neither |
|---|---:|---:|---:|---:|
| count | **6** | 6 | 1 | 11 |

The 6 "both" scenes (seq 4, 8, 14, 15, 22, 24) are mostly close, well-detected rear or parked views where
the alarm fraction barely changes between the on and off clips. There the decision is driven by the
vehicle, not the beacon. This repeats the problem seen on real data, now on pixel-identical pairs. For a
cleaner number the next run needs better detectability (see below). These pairs could become a cheap
regression check for any appearance-debiasing change (e.g. `tcn2d` / gating): same scene, beacon only.

## e1 — NVIDIA Omniverse / OpenUSD

* **USD export.** Antigravity's run of `sim/blender/export_usd.py` exported all 6 procedural vehicles to
  `dataset_syntetyczny/omniverse_v1/assets_usd/*.usdc` (16–34 kB each). Each file has one Xform prim per
  lamp unit, named `lamp_<group>_<part>_<k>`, and one `UsdPreviewSurface` material per group
  (`_materials/Vehicle_lamp_gK`). `asset_manifest.json` has the class, bounding boxes and units per group:
  12–16 units on the emergency vehicles. I checked the prim and material paths with Blender's bundled `pxr`.
* **Isaac Sim 6.2.0** is installed in `/home/natalia/Desktop/omniverse/env_isaaclab` (25 GB); Antigravity
  did the install, from official NVIDIA packages. Free disk 152 GB (above the 50 GB rule).
* **Replicator script** `sim/omniverse/replicator_beacons.py` (on main since `247dd1c`).
  * The version pushed at 23:24 had these problems:
    * it called `ffmpeg` (not on PATH), so it would crash after the first clip;
    * its JSONL used `class` instead of `cls` and had no `emergency` flag, so `label_carla` /
      `evaluate_carla` would ignore every label;
    * it had no masks or boxes;
    * lamp emission was not animated, and the sphere lights sat inside opaque lamp meshes;
    * there was no camera or sun randomisation, and the camera aperture was 4:3 against a 16:9 render.
  * The fixed version:
    * writes the CARLA format with the full manifest, and writes the manifest after every clip;
    * animates each group's emissive material together with sphere lights that sit outside the lamp meshes;
    * adds `UsdSemantics` labels (`emergency_vehicle`, `lamp_gK`, `vehicle`), per-frame semantic masks
      (`masks/<id>/NNNN.png`) and Replicator tight 2D boxes (`<id>.boxes.jsonl`);
    * randomises weather, sun, dome, camera height / pitch / yaw / focal length, scenario and PWM / exposure.
* **Not tested:** nothing in `sim/omniverse/` has run in Kit yet. Only the syntax compiles, and the API calls
  (`UsdSemantics.LabelsAPI`, annotator `get_data` layouts, `GfCamera` projection) are unverified against
  Isaac Sim 6.2.
* **Queue.** `night-omniverse-queued` (from `cache/wt_auto_main`, which is now at `a8bb3de` with the fixed
  script) is still waiting for ≥ 10 GB of free VRAM. I did not start a second Omniverse run. It will start
  by itself once the CARLA server is stopped. First thing to check after that run: masks and boxes against
  the projected JSONL boxes on a few frames.

## Missing / next steps

1. Detection gap: give the procedural vehicles more realistic geometry, or use CC0 car models (Poly Haven
   has few vehicles), or render mixed real-background composites. Until then E2E numbers mostly measure
   YOLO.
2. Blender v2 compose settings (no re-render needed; the passes are kept): lower lamp gain, temporal clutter
   in off clips, more amber negatives, possibly 2–3 extra variants per scene (the 24 scenes can give 200+
   clips in ~1 h of CPU).
3. Pretraining experiment not run (the task said evaluate only, and model changes need the user's approval):
   pretrain the `tcn2d` light stream on Blender + CARLA windows and fine-tune on real; use the matched pairs
   as an appearance-shortcut test.
4. Rolling-shutter clips for the c1 analysis are listed in the shared notes
   (`render_rolling_shutter_clips.csv`, readout / exposure / PWM per clip).
5. Omniverse: first real run, verifying masks and boxes, then a comparison of its flicker with
   `compare_flicker.py` like the one above.
