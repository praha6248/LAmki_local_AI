# LAmki_local_AI: Real-Time Emergency Vehicle Detection

Detects **active** emergency vehicles (police, fire truck, ambulance with flashing lights) in dashcam video.
Runs fully locally on Intel CPU / iGPU / NPU with OpenVINO.

## Setup (once)

1. Clone the repo and put the team dataset next to it:
   ```
   HackathonGdansk/
   ├── LAmki_local_AI/          <- this repo
   └── dataset_ujednolicony/    <- team dataset (optional, for testing and evaluation)
   ```
2. Install [uv](https://docs.astral.sh/uv/) (`scripts\run_app.bat` does it for you on Windows):
   - Windows: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
3. In the repo folder:
   ```
   uv sync                               # Python 3.12 + all dependencies into .venv
   uv run python tools/export_ov.py      # YOLO26s + CLIP + DINOv2 -> OpenVINO IR in models/ (~5 min)
   ```
   If `uv.lock` is not in the repo yet, `uv sync` creates it: commit it, so everyone gets the same versions.

## Run the app

Windows: double-click `scripts\run_app.bat` (runs the setup above on the first start).
Anywhere: `uv run python -m src.evd.app`.
Then **drag an MP4 into the window** (or click *Open video*).

## Run without a window

```
uv run python run.py --input video.mp4 --output out.mp4 --json out.jsonl [--device GPU] [--config configs/default.yaml]
```
`out.jsonl` has one line per frame: `frame_id, timestamp_ms, emergency_active, vehicles[box_2d, confidence,
lightbar_box_2d, track_id, type], fps`. All thresholds are in `configs/default.yaml`.

## Docker (alternative)

Start Docker Desktop, double-click `scripts\run_app_docker.bat` and use *Open video* (the dataset is under `/app/dataset`).
Linux: `xhost +local:docker`, then
`docker compose -f docker-compose.yml -f docker-compose.linux.yml -f docker-compose.gui-linux.yml run --rm evd`.

## Validation

```
uv run python tools/evaluate.py --split valid            # precision / recall / F1 / false alerts / time to alert
uv run python tools/dump_tracks.py --split valid         # per-track features -> output/tracks.csv (threshold tuning)
uv run python tools/benchmark.py --video clip.mp4        # FPS on CPU / GPU / NPU
```
Tune `configs/default.yaml` on `valid`, check once on `test`. Optional type classifier:
`tools/build_crops.py` + `tools/train_classifier.py` (or `scripts\docker_eval.bat` in Docker).
