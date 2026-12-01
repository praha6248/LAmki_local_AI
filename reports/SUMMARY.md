# Comparison of all methods

All numbers on the **test** split; models fitted on train, epochs / hyper-parameters / thresholds chosen on valid.

## 1. End-to-end on test videos (full OpenVINO pipeline, CPU)

Positive clips: long test clips with active lights; negative clips: test intersection videos (ordinary traffic).

| Method | Threshold | Clip recall | Neg. clips with false alarm | False alarm events / min | Median time to alarm [s] | Localisation recall (IoU≥0.3) |
|---|---|---|---|---|---|---|
| A-tcn | 0.87 | 11/13 (85%) | 2/12 | 0.90 | 1.53 | 0.53 |
| A-gru | 0.87 | 10/13 (77%) | 1/12 | 0.60 | 1.23 | 0.52 |
| B | 0.95 | 7/13 (54%) | 5/12 | 6.30 | 1.40 | 0.27 |
| B-fusion | 0.91 | 9/13 (69%) | 3/12 | 4.20 | 1.84 | 0.35 |
| B-noprior | 0.95 | 7/13 (54%) | 7/12 | 6.90 | 1.40 | 0.27 |
| K | — | 10/13 (77%) | 8/12 | 3.60 | 2.05 | 0.24 |

## 2. Throughput (Intel i5-14400F, OpenVINO CPU, idle machine)

| Method | 640x360 (ev_003) | 1280x720 (ev_004) | 1280x720 (tl_017) |
|---|---|---|---|
| A-tcn | 43.9 FPS | 43.1 FPS | 54.6 FPS |
| A-gru | 50.4 FPS | 49.3 FPS | 63.3 FPS |
| B | 76.1 FPS | 72.1 FPS | 94.5 FPS |
| B-fusion | 77.3 FPS | 71.1 FPS | 568.6 FPS |
| K | 23.1 FPS | 14.2 FPS | 22.7 FPS |

## 3. Decision model on shared decision points (offline, test)

Same tracks, frames and labels for every model; target = emergency vehicle **and** lights active.

| Model | F1 | Precision | Recall | ROC AUC | FPR intersections | FPR other vehicles in emergency clips |
|---|---|---|---|---|---|---|
| A-TCN | 0.737 | 0.635 | 0.878 | 0.971 | 0.0012 | 0.0657 |
| A-GRU | 0.718 | 0.670 | 0.772 | 0.968 | 0.0007 | 0.0498 |
| B-light | 0.160 | 0.172 | 0.149 | 0.835 | 0.0519 | 0.0073 |
| B-prior | 0.415 | 0.518 | 0.347 | 0.893 | 0.0214 | 0.0065 |
| B-fusion | 0.452 | 0.389 | 0.541 | 0.861 | 0.0379 | 0.0494 |

## 4. Variant A temporal models (16-frame windows, test)

| Model | Params | Decision F1 | Decision AUC | Light F1 | Type macro-F1 | CPU latency [ms] |
|---|---|---|---|---|---|---|
| TCN + attention | 292,103 | 0.831 | 0.967 | 0.824 | 0.645 | 0.58 |
| GRU + attention | 134,023 | 0.838 | 0.963 | 0.831 | 0.645 | 0.53 |

## 5. Embedding network on vehicle crops (5 types)

| Model | Split | Accuracy | Macro-F1 | Emergency vs civilian F1 | police | fire | ambulance | other_service | civilian |
|---|---|---|---|---|---|---|---|---|---|
| Student ResNet18-D + CBAM (INT8-ready) | valid | 0.755 | 0.578 | 0.802 | 0.58 | 0.65 | 0.83 | 0.00 | 0.83 |
| Student ResNet18-D + CBAM (INT8-ready) | test | 0.875 | 0.676 | 0.915 | 0.75 | 0.74 | 0.89 | 0.05 | 0.94 |
| Linear probe on frozen DINOv2-B (teacher) | valid | 0.758 | 0.632 | 0.878 | 0.68 | 0.49 | 0.79 | 0.33 | 0.87 |
| Linear probe on frozen DINOv2-B (teacher) | test | 0.807 | 0.615 | 0.890 | 0.68 | 0.69 | 0.76 | 0.04 | 0.91 |

## 6. Light-bar detector (YOLO11n fine-tuned on Roboflow lamps)

Test mAP50 0.955, mAP50-95 0.677; fires on only 15% of frames of active valid videos (domain gap), so the flicker mask remains the fallback.
