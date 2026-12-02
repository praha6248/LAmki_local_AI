# Blender close-up renders of emergency-vehicle beacons (`sim/blender/`)

Procedural dashcam close-ups of emergency vehicles with controlled beacon flicker, in the
per-frame JSONL format of the CARLA clips (`dataset_syntetyczny/carla_500`). Goal: material
for the light stream (`tcn2d`, which sees only temporal changes) where the flashing, not the
vehicle look, is the variable: every scene is rendered once and turned into matched clips that
differ only in the beacon signal (lights on with a global shutter, lights on with a rolling
shutter, lights off, amber / indicator negatives, lights switching on).

No external assets: vehicles, street and buildings are primitive geometry built in Python
(`vehicles.py`), so there are no licences to track. Tested with Blender 5.3.0 (snap,
`/snap/bin/blender`), EEVEE, headless.

## Files

| File | Runs in | What it does |
|---|---|---|
| `patterns.py` | any Python | flash patterns (PL triple-burst alternation, UK double flash, DE rotating, US red/blue quad, FR slow, steady), amber warning beacon, hazards, turn signals; LED PWM and per-row exposure integration (global / rolling shutter) |
| `vehicles.py` | Blender | ambulance van, police sedan / van, fire truck, civilian sedan / SUV; lamp units `lamp_<group>_<part>_<k>` in four groups `g0..g3` (bar left / right, low left / right) with one emission material per group and a point light per unit; street scene |
| `render_passes.py` | Blender | animates one scenario (`follow`, `oncoming`, `parked`, `crossing`) and renders per frame five linear `.hdr` passes: `base` (beacons off) and `g0..g3` (only that group lit, white); `meta.json` with projected vehicle / lamp boxes (lamp visibility by ray cast) |
| `render_batch.sh` | shell | balanced batch (scenario / vehicle / time of day cycle with the seed), one Blender at a time |
| `compose.py` | repo venv | `base + sum_g gain * colour_g * drive_g(row) * pass_g` per frame and variant, haze, bloom, filmic curve, noise; MP4 + JSON + JSONL + `manifest.csv` |
| `compare_flicker.py` | repo venv | light-stream descriptors of real / CARLA / Blender windows, per-domain AUC, KS distance, cross-domain transfer |
| `export_usd.py` | Blender | exports the vehicles with named lamp prims to OpenUSD for `sim/omniverse/` |

Why passes: light transport is linear, so one render of the scene per lamp group gives any
colour, flash pattern, PWM frequency, exposure and rolling-shutter readout afterwards, without
re-rendering, and the on / off clips of a scene are pixel-identical apart from the beacon light
(its glow, reflections on the body and on wet asphalt). Bloom is added in `compose.py`
(EEVEE Next has no bloom); EEVEE renders geometry motion blur. EEVEE ray tracing (wet-road
mirror reflections) is optional (`--raytracing`, about 8x slower) and was off for `blender_v1`.

## Run

```bash
# 1. Passes (GPU, ~0.25 s per pass at 1280x720, ~4 min per 180-frame sequence)
sim/blender/render_batch.sh ../dataset_syntetyczny/blender_v1/_passes 1 24 --samples 8

# 2. Clips + labels + manifest (CPU, ~4 min per sequence per worker)
OCL_ICD_VENDORS=/nonexistent PYTHONPATH=. .venv/bin/python -m sim.blender.compose \
    --passes ../dataset_syntetyczny/blender_v1/_passes --out ../dataset_syntetyczny/blender_v1 --workers 3

# 3. The usual CARLA tooling works on the result
python -m training.extract_tracks --carla --data ../dataset_syntetyczny/blender_v1 --out ../cache/blender_tracks
python -m training.build_sequences extract --data ../dataset_syntetyczny/blender_v1 --tracks ../cache/blender_tracks \
    --features ../cache/blender_feats_grid --student models/student_best.pt --extended-flash --flicker-grid
python -m training.evaluate_carla --carla ../dataset_syntetyczny/blender_v1 --split test --out reports/blender_test.json
```

## Labels

`<id>.jsonl` has one line per frame: `{"id", "mp4", "timestamp_s", "quality": "synthetic_blender",
"objects": [...]}`. The emergency vehicle: `cls` (`karetki` / `policja` / `straz_pozarna`),
`track_id`, `xyxy_norm`, `pixels` (box area x 0.8), `truncated`, `emergency: true`,
`lights_active` (state of the blue / red signal, not the instantaneous phase), `warning_light`
(amber beacon), `lamp_state` (`on` / `off` / `warning`), and `lamps`: every visible unit with
`part`, `group`, `xyxy_norm`, `lights_active`, `emitting` (group drive > 0.15 in this frame).
Civilian cars: `cls: "vehicle"`. Amber beacons, hazards and turn signals are `lights_active:
false` (hard negatives, as in `build_sequences`). `manifest.csv` has the CARLA columns plus
`pattern`, `rolling_shutter_ms`, `exposure_ms`, `pwm_hz`, `seq`; `coverage_group` is `active`,
`active_rolling_shutter`, `off_parked`, `off_driving`, `off_<pattern>` or `switch_on`.
Splits are by sequence (`seed % 5`: 0 test, 1 valid, else train), so matched clips never cross
splits.

## Limits

Primitive vehicles look like toys next to real cars (YOLO11n detects them only from roughly
70 px width); buildings are plain boxes; no rain drops / dirt; no lens distortion (labels stay
exact); haze is a uniform blend, not depth fog.

## Photographic mode (HDR panorama + textured glTF vehicle)

    blender -b --factory-startup -P sim/blender/render_passes.py -- --out OUT/_passes/seq_0201 --seed 201 \
        --scenario follow --vehicle ambulance_van --hdri german_town_street.hdr --gltf sprinter.glb

The panorama lights the scene and is the background (static camera at its centre, `--hdri-rot` turns
the road onto +X; 129.2 for Poly Haven *German Town Street*). A large ground plane re-projects the
panorama as seen from the camera and is modulated by the light it receives, so it carries the
vehicle's shadow in the base pass and the beacon glow in the group passes. `--gltf` imports a textured
vehicle (scaled to `--gltf-length`, front turned to +X with `--gltf-yaw`) and adds lamp units at
roof-bar, rear-corner and grille positions, so the lights on / off twins stay exact. Credit the
model and panorama authors (e.g. CC BY) next to any rendered set.
