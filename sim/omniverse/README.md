# Omniverse / OpenUSD Synthetic Emergency-Vehicle Pipeline (`sim/omniverse/`)

Generates ray-traced dashcam clips of emergency vehicles (`ambulance_van`, `police_sedan`, `police_van`, `fire_truck`) with physically lit `g0..g3` beacon groups (`pl_blue_alternate`, `uk_blue_double`, `de_blue_rotating`, `us_red_blue_quad`, `fr_blue_slow`, `amber_warning`, `hazards`, `off`) in the exact CARLA `.mp4` + `.jsonl` + `manifest.csv` format consumed by `training/build_sequences.py --carla-root` and `training/evaluate_carla.py`.

## 1. Export procedural vehicles to OpenUSD (`.usdc`)

CPU-only, takes ~5 seconds via Blender:

```bash
/snap/bin/blender -b --factory-startup -P sim/blender/export_usd.py -- \
  --out ../dataset_syntetyczny/omniverse_v1/assets_usd
```

Outputs `ambulance_van.usdc`, `police_sedan.usdc`, `police_van.usdc`, `fire_truck.usdc`, `civilian_sedan.usdc`, `civilian_suv.usdc` and `asset_manifest.json` (with exact `lamp_<group>_<part>_<k>` prim names and bounding boxes).

## 2. Run Omniverse Replicator automatically once GPU VRAM frees up

Uses the local Isaac Sim environment (`/home/natalia/Desktop/omniverse/env_isaaclab/bin/python`) with `OMNI_KIT_ACCEPT_EULA=YES`. If CARLA or another GPU job is running, `run_when_gpu_free.sh` waits until `>= 10 000 MiB` VRAM is free and enforces the `>= 50 GB` free-disk safety rule:

```bash
systemd-run --user --unit=night-omniverse-queued \
  sim/omniverse/run_when_gpu_free.sh 40 90
```

Or run immediately when GPU is free:

```bash
OMNI_KIT_ACCEPT_EULA=YES /home/natalia/Desktop/omniverse/env_isaaclab/bin/python \
  sim/omniverse/replicator_beacons.py \
  --assets ../dataset_syntetyczny/omniverse_v1/assets_usd \
  --out ../dataset_syntetyczny/omniverse_v1 --clips 40 --frames 90
```
