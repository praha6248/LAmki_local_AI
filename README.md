# LAmki_local_AI

LAmki detects emergency vehicles and warning lights in road video. The RESCUE LENS desktop app shows the annotated video,
a timeline, and separate assessments of vehicle type and light state. The CLI can also write per-frame JSON.

## Run locally

From the repository root, using the project’s Python environment:

```bash
python -m src.evd.app
python -m ev_pipeline data/video.mp4 --variant A --temporal tcn --json output/video.jsonl
```

Add `--no-display` for headless processing, `--realtime` to match the source frame rate, or `--max-frames N`
to check a short segment.

<details>
<summary>Run in Docker</summary>

Put videos in `data/`. Results go to `output/`.

```bash
# Headless on Linux or Windows
docker compose run --rm pipeline data/video.mp4 --no-display

# Preview on Windows with Docker Desktop, WSL2 and WSLg
docker compose -f docker-compose.yml -f docker/compose.windows-gui.yml run --rm pipeline data/video.mp4

# Preview on Linux with X11
xhost +local:docker
docker compose -f docker-compose.yml -f docker/compose.linux-gui.yml run --rm pipeline data/video.mp4
```

</details>

## Default model and latest benchmark

The desktop app and CLI variant A with TCN use the 16-sample `tcn_lab` and the fine-tuned YOLO11n vehicle detector.
The [default preset](ev_pipeline/variants.py) uses a score threshold of 0.45, one score at or above the threshold,
12 scores below it to clear an alarm, and a minimum of four temporal updates per track. Directories with only
the original TCN files fall back to `tcn`.

The 1 December 2026 run evaluated `tcn_lab` with 39 manual clip labels. Both models used the same vehicle detector.
Each configuration was tuned on valid, so the baseline in this table has its own alarm settings.

| Test metric | Baseline `tcn` | Candidate `tcn_lab` |
|---|---:|---:|
| Positive clips with an alarm | 22/30 | 23/30 |
| Median time to first alarm | 1.21 s | 1.60 s |
| Lights-off clips with a false alarm | 1/2 | 1/2 |
| Median processing throughput on CPU | 42 FPS | 48 FPS |

Time to first alarm is measured from the beginning of each detected clip. It includes the time before the
vehicle is tracked and the time needed to gather enough evidence. FPS measures processing throughput.

The deployed model is available as `models/temporal_tcn_lab.pt` and `models/temporal_tcn_lab.xml` / `.bin`.
To benchmark it with the settings from the run, use the command below with the same labels CSV.

```bash
.venv/bin/python -m training.evaluate_e2e --data ../dataset_ujednolicony --variants none \
  --custom tcn_lab:tcn_lab:yolo11n_vehicle_ft_int8_openvino_model/yolo11n_vehicle_ft.xml:0.45:1:12:4 \
  --out reports/tcn_lab_eval.json
```

### Where the alarm latency comes from

The temporal model starts scoring a track after 8 samples. In the 1 December validation recordings,
the tracks that raised the first alarm waited a median of 0.56 s from first appearing in the recorded
track output to their first score. Some slower clips also waited several seconds for a track or
for its score to reach the threshold.

Replaying the recorded validation scores at threshold 0.44 instead of 0.45 reduced the median
from 1.60 s to 1.13 s and detected the same 20 of 27 positive clips. Ordinary-traffic clips with
a false alarm increased from 1 of 11 to 2 of 11. Reducing the minimum from four updates to two
at threshold 0.45 kept the 1.60 s median and raised ordinary-traffic false alarms to 4 of 11.

A live replay of all 44 validation clips compared the combined alarm at 8 and 6 initial samples,
with target sampling rates of 15 and 30 FPS. All four settings detected the same 20 of 27 positive clips.
Starting after six samples at 15 FPS left the median at 1.60 s and raised ordinary-traffic false alarms
from 1/11 to 4/11. Six samples at 30 FPS reached 1.03 s and raised those false alarms to 5/11.
The default stays at eight samples and a target of 15 FPS.

For future training, match the window and sampling policy to inference. Annotate the first visible
warning light in each clip and measure median and p90 from that timestamp. Report missed detections
and false alarms separately.

### Separate vehicle and warning-lights alarms

Variant A reports two independent decisions. `emergency_vehicle_detected` uses the vehicle classifier,
and `warning_lights_detected` uses the warning-light estimate. With the default TCN preset, the vehicle
alarm can fire on its first qualifying score. The lights alarm waits for the configured minimum number
of temporal updates.
For `tcn_lab`, the vehicle threshold is 0.85 and the light threshold is 0.55. On valid, the vehicle
alarm detected 25/30 positive clips and triggered in 3/11 ordinary-traffic clips. The light alarm
detected 18/27 lights-on clips and triggered in 1/3 lights-off clips and 0/11 ordinary-traffic clips.
The results player and timeline show both alarms,
and the report records the first timestamp and active intervals for each. The frame JSON keeps the
combined `emergency_active` field for existing integrations. Detectors without separate classifiers
write `null` for the two independent fields.

In the 1 December training run, labelled video windows contained 1,421 examples of a service vehicle with
lights on and 9 with lights off, all from one clip. At a score threshold of 0.50, the light classifier
detected 57% of positive validation windows. Add real lights-off footage from several vehicle types
and annotate when the lights first become visible to measure and improve both alarms.

## Label clips, train and evaluate

This workflow uses the sibling `dataset_ujednolicony/` directory and the repo’s `.venv`.

1. Open the labelling window.

   ```bash
   .venv/bin/python -m training.label_lights --data ../dataset_ujednolicony --splits test valid
   ```

   Use **1–4** for lights on, lights off, mixed, or unclear. **S** changes speed, **Space** pauses,
   **←/→** step through paused video, **Backspace** goes back, and **N** skips a clip. Labels save
   immediately to `labels/light_state_long.csv`. By default, the list omits clips already marked
   `active` in the dataset manifest.

2. Install the systemd user service once, then click **Uruchom douczanie i testy** in the labelling
   window or start the service from the terminal.

   ```bash
   scripts/systemd/install.sh
   systemctl --user start --no-block lamki-quality
   ```

3. Check progress or open the latest report.

   ```bash
   systemctl --user status lamki-quality
   journalctl --user -u lamki-quality -f
   ```

   The service builds temporal windows, trains the TCN on train, exports it to OpenVINO, tunes the decision
   settings on valid and evaluates both models on test. New weights are exported as
   `models/temporal_tcn_lab_candidate.*`. The app continues to use the deployed `tcn_lab` until a new
   model is promoted. An `active` label makes a clip positive. An
   `inactive` label places it in the lights-off group, where any alarm is a false alarm.
   Results go to `reports/runs/<timestamp>/summary.md`, with metrics in `result.json` and logs in
   `run.log` and `steps.log`. The directory is local to each run.

To check the workflow with one training epoch and shorter evaluation, run
`.venv/bin/python -m training.quality_run --smoke` from the repository root.

## Pipeline architecture

The pipeline returns one record per frame.

```json
{"emergency_vehicle_detected": true,
 "warning_lights_detected": true,
 "emergency_active": true,
 "vehicles": [{"confidence": 0.97, "box_2d": [100, 120, 400, 320],
               "lightbar_box_2d": [170, 120, 230, 135]}]}
```

`box_2d` is the vehicle, `lightbar_box_2d` the separate box of its lights.

Available methods

| Method | Pipeline |
|---|---|
| **A** (`--variant A --temporal tcn|gru`) | YOLO11n INT8 → ByteTrack → path A: ResNet18-D + CBAM embedding (INT8, distilled from DINOv2) ‖ path B: adaptive HSV flash features → 16-frame window → 1D TCN or GRU with temporal attention → type + light heads |
| **B** (`--variant B`, `B-fusion`, `B-noprior`) | YOLO11n every 3rd frame → ByteTrack + extrapolation → rolling-median photometry (10 features, blown-out ring hue) → T1/T2/T3 cascade → logistic regression (+ DINOv2-S PCA-32 prior capped at ±0.15) → asymmetric hysteresis + gates; thresholds from `configs/default.yaml` of branch `luck` |
| **K** (`src/evd`, branch `test`) | YOLO26s + ByteTrack → rule-based flash analysis → DINOv2-S/CLIP type classifier → rule-based decision |

With OpenVINO, device priority lists select the detector (`GPU,CPU` by default) and the embedding
model (`NPU,GPU,CPU`). On systems with an Intel iGPU, `--hw-decode` and `--encoder qsv`
enable hardware decoding and encoding. The desktop app saves a JSON report alongside the annotated
video under `output/app/`.

Scripts for dataset assembly, training, OpenVINO export and evaluation are in [training/](training/).
Most weights are in [models/](models/). To regenerate the large CLIP vision weights, use
[`training/export_openvino.py`](training/export_openvino.py).

## Earlier evaluations

Full tables: [`reports/SUMMARY.md`](reports/SUMMARY.md). The test tables below use the original clip labels. The final section covers model selection on valid.

### End-to-end on test videos (OpenVINO, CPU)

13 positive clips (long clips with active lights), 12 negative clips (intersections, ordinary traffic).

| Method | Clip recall | Neg. clips with false alarm | False alarms / min | Median time to alarm [s] | Localisation recall (IoU≥0.3) | FPS 1280x720 |
|---|---|---|---|---|---|---|
| **A-tcn** (earlier baseline) | **11/13** | 2/12 | 0.90 | 1.53 | **0.53** | 43 |
| A-gru | 10/13 | **1/12** | **0.60** | **1.23** | 0.52 | 49 |
| B | 7/13 | 5/12 | 6.30 | 1.40 | 0.27 | 72 |
| B-fusion | 9/13 | 3/12 | 4.20 | 1.84 | 0.35 | 71 |
| B-noprior | 7/13 | 7/12 | 6.90 | 1.40 | 0.27 | — |
| K | 10/13 | 8/12 | 3.60 | 2.05 | 0.24 | 14 |

### Quality improvements: before / after on test

Four variant-A configurations were fixed on **valid** (`training/tune_decision.py`) and then evaluated once on
test (`training/evaluate_e2e.py --custom ...`, report `reports/e2e_quality.json`). 13 positive and 12 negative clips.

| Configuration | Detector | Temporal | Thr / attack / release / min updates | Clip recall | Neg. clips with false alarm | False alarms / min | Median time to alarm [s] | Localisation recall | FPS |
|---|---|---|---|---|---|---|---|---|---|
| old A-tcn | YOLO11n COCO | TCN 16 | 0.87 / 2 / 5 / 1 | 11/13 | 2/12 | 0.90 | 1.53 | 0.53 | 44 |
| old, tuned decision | YOLO11n COCO | TCN 16 | 0.90 / 2 / 3 / 1 | 10/13 | 1/12 | 0.60 | **1.23** | 0.53 | 50 |
| new detector | **YOLO11n fine-tuned** | TCN 16 | 0.90 / 4 / 8 / 6 | **13/13** | 1/12 | 0.60 | 1.53 | **0.60** | 46 |
| **new detector + TCN 32** (best on valid) | **YOLO11n fine-tuned** | **TCN 32 (E4)** | 0.40 / 1 / 5 / 2 | 12/13 | **0/12** | **0.00** | 1.40 | 0.57 | 49 |

Differences of one clip are within noise for 13 / 12 clips. The TCN-32 model is poorly calibrated: its scores sit in a
narrow band, so on valid the threshold 0.35 gives 7/11 false-alarm clips and 0.45 drops recall to 64 %; the new
detector with the 16-frame TCN is less sensitive to the threshold.

### Quality experiments on valid

Candidate weights are in `models/experiments/`.

**Vehicle detector** (recall of annotated vehicles on valid video frames, `training/eval_detector.py`):

| Detector | Recall IoU≥0.3 | Recall IoU≥0.5 | Large vehicles IoU≥0.3 |
|---|---|---|---|
| YOLO11n COCO (current) | 0.681 | 0.541 | 0.598 |
| YOLO11n COCO, imgsz 960 | 0.677 | — | — |
| YOLO11m COCO | 0.699 | — | — |
| YOLO11n COCO INT8 OpenVINO (current runtime) | 0.690 | 0.541 | 0.607 |
| YOLO11n fine-tuned, single class, epoch 8 (`yolo11n_vehicle_ft.pt`, chosen on valid) | 0.777 | 0.607 | 0.723 |
| YOLO11n fine-tuned, epoch 14 (`experiments/yolo11n_vehicle_ft_interim.pt`) | 0.734 | 0.594 | 0.679 |
| YOLO11n fine-tuned, epoch 30 (final) | 0.712 | 0.568 | 0.652 |
| **YOLO11n fine-tuned, epoch 8, INT8 OpenVINO** (`yolo11n_vehicle_ft_int8_openvino_model`) | **0.803** | **0.607** | **0.777** |

Fine-tuning data (`training/build_det_dataset.py`): EVdet + BDD100K vehicles mapped to one class, plus annotated
video frames with YOLO11m pseudo-labels for the other vehicles. Recall on our videos peaks early (epoch 8) and then
drifts towards the image datasets, so the checkpoint is chosen by video recall on valid, not by the YOLO val mAP.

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

* fine-tuning the detector on our domain gives the largest single gain (INT8 runtime: +11 pp recall, +17 pp on large vehicles);
* longer windows help a little (32 > 24 ≈ 16);
* all temporal models still rely mostly on appearance (frozen FPR 0.60–0.80): train has only 9 windows of an
  emergency vehicle with lights off, so the light state cannot be learned from flicker alone;
* lamp-detector pseudo-labels from the flicker mask (`training/build_lamp_pseudo.py`) are not usable: they mark
  brake / tail lights and signs instead of the light bar, so the lamp detector was not retrained. A real gain here
  needs hand-labelled light-bar boxes on video frames.
