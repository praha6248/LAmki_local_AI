# LAmki_local_AI
Uruchomienie lokalnie:

python -m ev_pipeline data/video.mp4
Inne przydatne flagi: --no-display, --realtime (tempo jak w oryginalnym wideo), --max-frames N, --no-video, --no-json.

Docker (filmy wrzucamy do data/, wyniki pojawiają się w output/):

Bez okna podglądu (Linux i Windows):

docker compose run --rm pipeline data/video.mp4 --no-display
Z oknem podglądu na Windows (Docker Desktop z WSL2/WSLg):

docker compose -f docker-compose.yml -f docker/compose.windows-gui.yml run --rm pipeline data/video.mp4
Z oknem podglądu na Linuksie: najpierw xhost +local:docker, potem:

docker compose -f docker-compose.yml -f docker/compose.linux-gui.yml run --rm pipeline data/video.mp4

## Edge architecture (branch `feature/edge-pipeline`)

Goal: detect **emergency vehicles with active lights** and return per frame

```json
{"emergency_active": true,
 "vehicles": [{"confidence": 0.97, "box_2d": [x_min, y_min, x_max, y_max],
               "lightbar_box_2d": [x_min, y_min, x_max, y_max]}]}
```

`box_2d` is the vehicle, `lightbar_box_2d` the separate box of its lights.

Methods (all selectable with `--variant`; the desktop GUI runs one fixed method):

| Method | Pipeline |
|---|---|
| **A** (`--variant A --temporal tcn|gru`) | YOLO11n INT8 → ByteTrack → path A: ResNet18-D + CBAM embedding (INT8, distilled from DINOv2) ‖ path B: adaptive HSV flash features → 16-frame window → 1D TCN or GRU with temporal attention → type + light heads |
| **B** (`--variant B`, `B-fusion`, `B-noprior`) | YOLO11n every 3rd frame → ByteTrack + extrapolation → rolling-median photometry (10 features, blown-out ring hue) → T1/T2/T3 cascade → logistic regression (+ DINOv2-S PCA-32 prior capped at ±0.15) → asymmetric hysteresis + gates; thresholds from `configs/default.yaml` of branch `luck` |
| **K** (`src/evd`, branch `test`) | YOLO26s + ByteTrack → rule-based flash analysis → DINOv2-S/CLIP type classifier → rule-based decision |

Run:

```bash
python -m ev_pipeline video.mp4 --variant A --temporal tcn --json output/video.jsonl
python -m src.evd.app        # desktop GUI (RESCUE LENS): add video -> analysis -> results
EVD_METHOD="B: photometric cascade" python -m src.evd.app   # or --method; default "A: CNN + TCN"
```

The GUI follows the Figma redesign (light and dark theme): upload screen, progress screen and a results
screen with a player (vehicle and light-bar boxes), a detection timeline and one card per emergency
vehicle with two independent assessments, vehicle type and light state (active / inactive / cannot be
assessed). A JSON report (`output/app/<video>_report.json`) is written next to the annotated video.

Devices are chosen by OpenVINO priority lists (`--detector-device GPU,CPU`, `--embed-device NPU,GPU,CPU`) with a
compile cache; VA-API decoding (`--hw-decode`) and `h264_qsv` encoding (`--encoder qsv`) are used when an Intel iGPU is present.

Training and evaluation scripts are in `training/` (crops, tracks, student distillation, temporal models,
cascade calibration, OpenVINO export, offline and end-to-end comparison). Train/valid/test follow the dataset
split (`podzial`): weights are fitted on train, epochs/hyper-parameters/thresholds are chosen on valid, test is
used only for the final numbers in `reports/`. Large weights live in `models/` and are not committed.
