# Synthetic CARLA data for variant A (2026-12-01)

Goal: fewer alarms on emergency vehicles whose lights are off. The real test set
has only two such clips, so 170 CARLA clips were generated with controlled light
states (`../dataset_syntetyczny/carla_500`: 48 lights on / switching, 122 lights off,
of which 36 parked).

## What was done

* `training/evaluate_carla.py`: end-to-end evaluation on CARLA clips, per light
  state, coverage group (`active`, `off_parked`, `off_driving`) and weather.
* `training/extract_tracks.py --carla`, `build_sequences.py --carla-*`,
  `train_temporal.py --carla-share`, `quality_run.py --carla-root --carla-eval`:
  CARLA train/valid clips as an extra training source (labels from the per-frame
  ground truth, train split only). Tuning and selection stay on the real valid clips.
* CARLA renders beacons as small, dim emissive patches: in about a third of the
  lights-on clips no flashing was visible (rear views, fog, wet roads). The
  generator now paints an LED glow on the calibrated lamp units in the frames
  where they flash (`generator_syntetyczny/beacon_boost.py`; existing clips
  post-processed with `boost_existing.py`, originals in `odrzucone/pre_boost/`).
  A lights-on window is labelled positive only when lamp units are visible in at
  least 30 % of its frames.
* Lamp detector fine-tuned on roof ROIs (`training/build_lamp_carla.py`, Roboflow +
  CARLA): real-ROI mAP50 0.016 vs 0.000 for the current one, CARLA ROIs 0.50.
  The CARLA lamps do not transfer; the lamp detector is unchanged.

## Results (decision parameters tuned on real valid, real test evaluated once)

| Model | Valid recall | Valid FA intersections | Valid FA lights off | Test recall | Test FA intersections | Test FA lights off | Test time to alarm |
|---|---|---|---|---|---|---|---|
| **tcn_lab (current default)** | 74 % | 18 % | 67 % (2/3) | **73 %** | 0 % | 50 % (1/2) | 1.53 s |
| tcn + CARLA (share 0.15, boosted) | 70 % | 27 % | 33 % (1/3) | 67 % | 0 % | 50 % (1/2) | 1.27 s |
| tcn2 + CARLA | 33 % | 27 % | 0 % | 33 % | 0 % | 50 % | 3.03 s |
| tcn + CARLA (share 0.5, before boost) | 7 % | 0 % | 0 % | 7 % | 0 % | 0 % | 10.7 s |

CARLA test (synthetic, not used for selection):

| Model | Lights on (6) | Off, parked (12) | Off, driving (25) |
|---|---|---|---|
| tcn_lab | 17 % | 42 % | 12 % |
| tcn + CARLA | 17 % | 58 % | 16 % |
| tcn2 + CARLA | 0 % | 8 % | 0 % |

Reports: `reports/runs/20261201_1942` (share 0.5) and `reports/runs/20261201_2034`
(boosted, share 0.15); not versioned.

## Conclusions

* No candidate beats tcn_lab on the real test, so the defaults stay unchanged.
* Adding CARLA trades recall for fewer lights-off alarms; with too much synthetic
  data (share 0.5) the model almost stops alarming. The differences on valid are
  single clips (1 of 3, 1 of 11).
* Even with paired CARLA data (the same vehicle with lights on and off), parked
  lights-off vehicles still trigger alarms. The temporal model keeps relying on the
  appearance embedding (128-D) more than on the 6 flash features. The next step should
  attack this directly: a light decision that only sees the flash features (or a
  flicker-evidence gate on the alarm), with the embedding used for the vehicle type only.
