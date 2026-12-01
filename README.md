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
used only for the final numbers in `reports/`. Weights are committed in `models/` (except
`models/clip_vision_ov/model.bin`, 175 MB, above the GitHub file limit; re-export it with `training/export_openvino.py`).

## Comparison so far

Full tables: [`reports/SUMMARY.md`](reports/SUMMARY.md). All numbers on the **test** split (fitted on train,
chosen on valid).

### End-to-end on test videos (OpenVINO, CPU)

13 positive clips (long clips with active lights), 12 negative clips (intersections, ordinary traffic).

| Method | Clip recall | Neg. clips with false alarm | False alarms / min | Median time to alarm [s] | Localisation recall (IoU≥0.3) | FPS 1280x720 |
|---|---|---|---|---|---|---|
| **A-tcn** (GUI default) | **11/13** | 2/12 | 0.90 | 1.53 | **0.53** | 43 |
| A-gru | 10/13 | **1/12** | **0.60** | **1.23** | 0.52 | 49 |
| B | 7/13 | 5/12 | 6.30 | 1.40 | 0.27 | 72 |
| B-fusion | 9/13 | 3/12 | 4.20 | 1.84 | 0.35 | 71 |
| B-noprior | 7/13 | 7/12 | 6.90 | 1.40 | 0.27 | — |
| K | 10/13 | 8/12 | 3.60 | 2.05 | 0.24 | 14 |

### Quality experiments (branch `feature/quality`, work in progress, **valid** only)

Test has not been used for these yet; the final before/after comparison on test follows once the pieces are
integrated. Candidate weights are in `models/experiments/`.

**Vehicle detector** (recall of annotated vehicles on valid video frames, `training/eval_detector.py`):

| Detector | Recall IoU≥0.3 | Recall IoU≥0.5 | Large vehicles IoU≥0.3 |
|---|---|---|---|
| YOLO11n COCO (current) | 0.681 | 0.541 | 0.598 |
| YOLO11n COCO, imgsz 960 | 0.677 | — | — |
| YOLO11m COCO | 0.699 | — | — |
| **YOLO11n fine-tuned, single class** (`yolo11n_vehicle_ft_interim.pt`, epoch ~15/30) | **0.777** | **0.607** | **0.723** |

Fine-tuning data (`training/build_det_dataset.py`): EVdet + BDD100K vehicles mapped to one class, plus annotated
video frames with YOLO11m pseudo-labels for the other vehicles.

**Temporal model** (decision target = emergency vehicle with active lights, `training/eval_temporal.py`).
*Frozen FPR* = share of windows built from one repeated frame (no flicker) still scored as "lights on"; it shows
how much the model relies on appearance instead of flicker.

| Model | Window | Recipe | AUC | Best F1 | Frozen FPR | Type F1 |
|---|---|---|---|---|---|---|
| TCN (current) | 16 | — | 0.893 | 0.692 | 0.71 | 0.561 |
| GRU (current) | 16 | — | 0.914 | 0.683 | 0.73 | 0.562 |
| TCN E2 | 16 | frozen negatives 30 % | 0.915 | 0.678 | 0.63 | 0.555 |
| TCN E3 | 16 | frozen negatives 15 % | 0.915 | 0.671 | **0.60** | 0.559 |
| TCN E4 | 16 | frozen negatives 30 % + hard negatives | 0.912 | 0.699 | 0.75 | 0.561 |
| TCN E4 | 24 | same as E4 | 0.926 | 0.696 | 0.80 | 0.567 |
| GRU E4 | 24 | same as E4 | 0.908 | 0.706 | 0.65 | 0.559 |
| **TCN E4** | **32** | same as E4 | **0.943** | **0.714** | 0.75 | 0.564 |
| GRU E4 | 32 | same as E4 | 0.927 | 0.708 | 0.67 | 0.565 |

Windows of different length come from slightly different track sets, so the final choice is made end-to-end on the
valid clips (`training/tune_decision.py`, which also tunes threshold / hysteresis / minimum track age).

Findings so far:

* fine-tuning the detector on our domain gives the largest single gain (+10 pp recall, +12 pp on large vehicles);
* longer windows help a little (32 > 24 ≈ 16);
* all temporal models still rely mostly on appearance (frozen FPR 0.60–0.80): train has only 9 windows of an
  emergency vehicle with lights off, so the light state cannot be learned from flicker alone;
* lamp-detector pseudo-labels from the flicker mask (`training/build_lamp_pseudo.py`) are not usable: they mark
  brake / tail lights and signs instead of the light bar, so the lamp detector was not retrained. A real gain here
  needs hand-labelled light-bar boxes on video frames.
