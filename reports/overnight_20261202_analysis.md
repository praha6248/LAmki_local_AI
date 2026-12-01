# Overnight analysis 2026-12-02: rolling-shutter banding (c1), flash signature (c2), uncertainty and safe mode (c3)

Session `wt_analysis` (branch `night-analysis` → `main`). Nothing in `EdgeConfig` or the
default weights was changed. The five ensemble members stay untracked in `../cache/c3_ens/`
and are not candidates for the default.

Antigravity ran parts of c1–c3 while this session was paused by the usage limit (commits
`ec72d10` and `786cab6`, results in `../cache/night/analysis/`). This report checks those
results and reruns what was wrong. Where a number differs from the shared board, the reason
is given.

**Summary**

| Item | Verdict |
|---|---|
| c1 rolling-shutter LED banding | **No-go.** Not visible in our 360p–980p H.264 clips. No feature was added. |
| c2 flash-type classification | **Not shown to work.** Too little training data: 4 amber-warning tracks, no turn-signal labels. The per-track flash rate is not measurable with the current signature (correlation with ground truth −0.16). **External test on 14 public warning/turn clips: 0/7 warning and 0/7 turn recognised**; the amber channel barely fires on amber lamps. The default detector raises false alarms on 3/7 amber-warning clips (snowplows / road work) and on 0/7 turn signals. |
| c3 uncertainty | Ensemble = tcn_lab in ranking (test AUC 0.924 vs 0.927). It is better calibrated than tcn_lab (test ECE 0.11 vs 0.27) but not better than its best member. Missed vehicles are confident misses: only 5 % of the false negatives are in the uncertain bucket. Among alarms, **ensemble disagreement does not flag false alarms** (AUROC 0.19 on test, i.e. false alarms look *more* certain); the plain distance to the threshold does better (0.73). |
| c3 safe mode | `ev_pipeline/safe_mode.py` + tests. Window level, test: 18 % of alarm windows go to CAUTION, catching 39 % of the false-alarm windows and delaying 13 % of the true ones. **Clip-level replay on test: recall 67 % → 53 % with no false alarm removed** (valid: FA 27 % → 0 %). No benefit on test; do not use it as an automatic brake on this evidence. |

---

## c1: Rolling-shutter LED banding — no-go

Probe: `training/probe_banding.py` (on main since `ec72d10`; it is this session's script).
Rows: `../cache/night/analysis/c1_banding/probe_rows.json`.

Inputs: the 451 labelled on/off lamp phases of the long clips (`lampy_na_klatkach.jsonl`).
The target track is the one closest to the manual vehicle boxes. The lamp region is the
box-relative position of the strongest blob of the labelled colour, taken from the clip's
on-frames. Usable: 21 clips; 127 beacon-on, 164 beacon-off, 208 tail/brake-light and 204
headlight patches as the "steady light" reference. Metrics: vertical vs horizontal
high-pass energy (`aniso`), periodicity of the detrended row profile for periods 2–12 rows
(`rowper`), and sign changes of the row profile (`zc`), on luma and on colour chroma.

| Metric (luma) | AUC on vs off (pooled) | AUC on vs steady lights | median per-clip AUC on vs off |
|---|---:|---:|---:|
| `aniso` | 0.43 (wrong direction) | 0.58 | 0.39 |
| `rowper` | 0.59 | 0.69* | 0.49 |
| `zc` | 0.47 | 0.56 | — |
| chroma `zc` | 0.56 | 0.65* | 0.55 |

\* Confounded by patch size: beacon patches are about 21 rows tall, tail/head-light
patches 9–12 rows.

* Within a clip, on and off frames are indistinguishable (median AUC ≈ 0.5). The few clips
  with AUC > 0.7 (5/20) are what chance gives with 6–20 frames per clip.
* The higher-resolution clips (720p, 980p) show no effect either: `rowper` on 4.25 vs off
  4.44 at 720p.
* Visual check (patch montages, 8× nearest-neighbour, [beacon-on montage](overnight_20261202_analysis/c1_montage_on.jpg)): lit lamp cores are smooth,
  **clipped** (V = 255) blobs with 8×8 macroblock artefacts. No horizontal bands are
  visible on any patch.

Why: the beacon is 5–20 rows tall at 360p, so a band period of several rows (PWM in the kHz
range, line time of a 1080p sensor, then downscaling) gives at most one or two periods per
lamp. Clipping of the core removes the brightness modulation, and H.264 at YouTube
bitrates smooths the remaining row structure. Beacons are also often driven with constant
current while on; the flash pattern is the only modulation. **No "pulsed LED" feature was
added**, so the time-to-alarm evaluation did not apply. A raw-sensor camera at native
resolution with a fixed short exposure could revisit this; our data cannot.

## c2: Flash-pattern signature and light-type classification — not shown to work

Code: `training/flash_signature.py` (this session's script, with Antigravity's chroma fix
from `ec72d10`). It has four stages: `extract` (4×8 whole-box grid of V and blue/red/amber
chroma at the native frame rate), `evaluate`, `mine-turn` and, new tonight, `freq-check`.

### What was wrong in the first evaluation

1. **Antigravity's bug report was correct.** With signed chroma, amber `(R+G)/2 − B` is
   exactly −blue, so their power spectra were identical. The fix rectifies the chroma.
   However, the "fixed" results (`c2_signature_fixed.json`) were computed on grids
   extracted at 22:06 with the **old** signed `cell_grid`, before the fix. The turn-signal
   mining (`c2_turn/`, 23:05) ran before the fix. Tonight both were re-extracted and rerun
   with the code on main: `../cache/night_analysis/c2_grids_v2`, `c2_signature_v2.json`,
   `c2_turn_v2/`.
2. **The class balance makes the headline numbers meaningless.** Valid and test contain no
   amber-warning windows and no turn signals. "Balanced accuracy" is therefore the mean of
   emergency and no-flash recall, and the no-flash class has 2 tracks in valid and 2 in
   test.

### Results (rerun with fixed grids; classes emergency / warning / none)

| Windows (tracks) | emergency | warning | none |
|---|---:|---:|---:|
| train | 298 (62) | 11 (4) | 83 (14) |
| valid | 71 (14) | 0 | 12 (2) |
| test | 78 (18) | 0 | 4 (2) |

| Model | valid bal. acc | test bal. acc | 5-fold CV by clip (all splits, 3 classes) |
|---|---:|---:|---:|
| logreg | 0.80 | 0.54 | — |
| GBDT | 0.54 | 0.42 | **0.33** (chance = 0.33; warning recall 0/11) |
| colour rule (amber → warning) | 0.26* | 0.43* | — |

\* Numbers from the first run; the rule does not depend on the fix.

Valid and test disagree by up to 0.26 because they rest on 2 + 2 no-flash tracks.
Clip-grouped CV is at chance and never recognises a warning window. Colour does not
separate the classes either: the warning set includes a red tow-truck lamp (`ev_103`) and
blue plough lamps (`ev_108`, `ev_193`).

### Does the signature measure the flash rate? (`freq-check`, new)

The 19 manual on/off sequences labelled at 0.1 s (`sekwencje_migania.jsonl`) give a
ground-truth flash rate (median 2.1 Hz). Flash-rate estimates on the target track, using
the grid cells of the labelled colour:

| Estimator | within 0.5 Hz of truth | Pearson r | median |
|---|---:|---:|---:|
| `signature()` `f_dom` (0.8 s detrend) | 9/19 | 0.00 | 1.23 Hz |
| spectrum argmax (0.5 s detrend) | 6/19 | −0.16 | 2.28 Hz |
| f-weighted spectrum | 6/19 | −0.43 | 2.44 Hz |
| autocorrelation | 7/19 | −0.18 | 2.14 Hz |

None of them tracks the true rate. `f_dom` sits near the bottom of the band for every
class, including "none": the 1/f drift of box jitter and exposure dominates. The labelled
sequences are only 0.7–1.9 s long (one to four cycles), and a 4×8 whole-box grid mixes
several lamps, the body and the background. So **frequency, double-flash and left/right
alternation cannot be read reliably from a 2.5 s track window with this signature**, and
any classifier on top of it learns colour and brightness, not pattern.

### External test on public warning-light and turn-signal clips (evaluation only)

Clips: `dataset_pobrane/warning_lights/` (53 Pexels clips, visually checked, see
`reports/warning_lights_clips.md`). Used for evaluation only: they were never used for
training or tuning. Stage `flash_signature.py external`; result
`reports/overnight_20261202_analysis/c2_external.json`.

* Truth per clip:
  * emergency = the 16 real test clips with labelled lights-on emergency tracks;
  * warning = 5 `active` + 2 `probable_active` Pexels clips;
  * turn/hazard = 5 + 2 Pexels clips;
  * none = the 29 Pexels `no_visible_lights` clips plus the 2 real lights-off test clips.
* Tracks: YOLO11n + ByteTrack, the same as the cached tracks. Per clip, the track with
  the strongest 1–8 Hz flicker is classified (mean class probability over its 2.5 s
  windows). For 9 clips there was no usable track (close-ups of a single lamp), so
  whole-frame grids were used instead.
* Training: real train + valid windows (369 emergency, 11 warning, 95 none). **There is
  no turn-signal training data**, so the classifiers cannot output "turn". The hand rule
  can: weak flicker → none; amber and one-sided or low → turn; amber → warning; otherwise
  emergency.

| Clip-level recall | emergency (16) | warning (7) | turn/hazard (7) | none (31) | balanced acc (chance 0.25) |
|---|---:|---:|---:|---:|---:|
| logreg | 69 % | **0 %** | **0 %** | 52 % | 0.30 |
| GBDT | 88 % | **0 %** | **0 %** | 35 % | 0.31 |
| hand rule | 75 % | **0 %** | **0 %** | 29 % | 0.26 |

* **Not one warning or turn clip is recognised by any method.** Warning clips go to
  "emergency" (GBDT 7/7), and turn clips go to "emergency" or "none".
* The amber channel hardly fires on real amber lamps. The share of amber flicker energy is
  0.001–0.03 on 4 of 5 active warning clips, while the **red** channel carries the energy.
  The rectified chroma definitions overlap: an amber lamp (R ≫ G > B) also raises
  `R − (G+B)/2`. The rule "amber → warning" therefore almost never triggers. A
  hue-based amber/red split (e.g. OpenCV hue 8–24 vs 0–7 / 165–179, as in `flash.py`)
  is needed.
* The one cue that does differ is one-sidedness: turn clips have `lr_balance` 0.66–0.99 in
  4 of 7 clips, compared with 0.09–0.84 for warning clips. With 7 clips per class this is
  a hint, not a result.
* "none" vs "emergency" is weak as well: 52 % none recall at best. Pexels work-vehicle
  clips with lights off often have strong flicker from camera motion, reflections and
  exposure changes.

**Detector false alarms on these clips** (default `tcn_lab` 0.45 / 1 / 12 / 4,
`training.evaluate_lights_off_extra`; every alarm is false):

| Set | clips with an alarm | false-alarm events per min | alarm frames |
|---|---:|---:|---:|
| active + probable_active (14) | **3/14 (21 %)** | 9.5 | 6.4 % |
| … amber warning (7) | **3/7**: 35657858 (tractor snowplow, amber roof beacon, active), 29867925 (snowplow pickup, probable), 36373428 (amber dome beacon, probable) | | |
| … turn / hazard (7) | 0/7 | | |
| unclear (7; beacon state not verifiable, so not counted above) | 5/7 | 10.5 | 37 % |
| … snowplow 30433897 (blue lamps on a non-emergency vehicle, possibly lit) | alarm 96 % of frames | | |
| … snowplow 36554482 | alarm 96 % of frames | | |

Both snowplows alarm in 96 % of their frames. A blue lamp on a non-emergency vehicle
cannot be told apart by colour, and the detector has no vehicle-type cue strong enough to
veto it. If these lamps are really lit, this case needs a vehicle-type gate, e.g.
`min_type_prob` with snowplows as a hard negative type, or local rules.

Amber beacons on snow-clearing and road-work vehicles are a real false-alarm source for
the default detector. Turn signals and hazard lights did not trigger it. These are the
same vehicle classes that the training labels count as hard light negatives
(`WARNING_VIDEO_CLASSES`). The 4 warning tracks in train are evidently not enough to
teach this.

### Turn signals

There are no turn-signal labels. The amber heuristic (`mine-turn`) was re-run on the
fixed grids. Its top 14 candidates (`c2_turn_v2/cand_*.jpg`) are yellow number plates and
yellow liveries moving with the box, an ambulance livery, brake lights and buses. None is
a verifiable turn signal at 12 frames per strip. **The turn/hazard class is not
evaluated.**

### What it would take

* Labels: at least ~20 amber-warning and ~30 turn/hazard tracks per split, from clips with
  known `klasa` plus a light-state check.
* Measurement: a lamp-localised ROI (lamp detector boxes, `cache/lamp_real_yolo`) instead
  of the whole box, windows of 4 s or more, and a drift-robust rate estimator, validated
  with `freq-check` before training a classifier.

## c3: Uncertainty, calibration and safe mode

### Setup

* Ensemble: 5 seeds of the tcn_lab recipe (`train_temporal --models tcn --epochs 60
  --patience 12 --emb-drop 0.5 --wd 0.05 --still-light-ignore --freeze-neg 0.3`), on the
  windows of the run that produced tcn_lab (`quality_runs/20261201_1628/seq`).
  *Deviation:* the original hard-negative model `temporal_tcn.pt` no longer exists, so
  `temporal_tcn_lab.pt` was used. Checkpoints: `../cache/c3_ens/temporal_tcn_s{1..5}.pt`.
  The reference is tcn_lab itself.
* Evaluator: `training/eval_c3_uncertainty.py`, rewritten tonight. Result:
  `reports/overnight_20261202_analysis/c3_uncertainty_v2.json`.
* Window level only: the 16-sample windows of real valid/test, plus the windows of the 43
  CARLA test clips by weather. **No end-to-end (clip-level, hysteresis) evaluation of the
  ensemble or the safe mode was run.**

### What was wrong in the first evaluator (`786cab6`)

1. **Test-label leakage:** the decision threshold (`thr_best`) was tuned separately on
   each split, including test, before the errors were bucketed. Now the valid threshold
   (0.11) is reused unchanged on test and CARLA.
2. **No baseline:** "67 % of errors in the top-20 % bucket" had no reference. Now a random
   bucket (≈ 20 %) and the plain distance to the threshold (no ensemble needed) are
   reported next to it.
3. **Valid light F1 = 0.03 is an artefact.** It is computed at a fixed 0.5 threshold. The
   light heads of the new seeds are temperature-scaled down (median P(light) on positive
   windows 0.24–0.58, on negatives 0.05–0.12), so almost nothing crosses 0.5. Ranking is
   fine: decision AUC 0.87–0.89 on valid.
4. **Valid ECE is in-sample:** `train_temporal` fits the temperatures on valid. Only test
   ECE is an honest calibration number.
5. **Target definition:** the old evaluator dropped `other_service` tracks. The new one
   uses `decision_targets` from training (they count as emergency). Absolute ECE therefore
   differs from the board (valid 0.092 here vs 0.060 there); the conclusions do not.

### Calibration and ranking (decision score p_emergency × p_light)

| | valid AUC | valid ECE | test AUC | test ECE | CARLA test AUC | CARLA ECE |
|---|---:|---:|---:|---:|---:|---:|
| members s1…s5 | 0.872–0.890 | 0.065–0.119 | 0.913–0.937 | 0.083–0.137 | 0.578–0.640 | 0.087–0.121 |
| **ensemble mean** | 0.888 | 0.092 | 0.924 | 0.113 | 0.606 | 0.099 |
| tcn_lab (default) | 0.886 | 0.244 | **0.927** | 0.266 | 0.545 | 0.271 |

* The ensemble does **not** rank better than tcn_lab on real test. It is not better
  calibrated than its best member (s2: test ECE 0.083); averaging differently scaled
  members does not calibrate.
* tcn_lab's score is poorly calibrated (ECE 0.27; median P(light) 0.42 on light-negative
  windows). That does not matter for the hysteresis, which works on a tuned threshold, but
  tcn_lab's raw score must not be read as a probability (e.g. in V2X messages).
* On CARLA test all models are near chance at window level (AUC 0.55–0.64): the synthetic
  domain gap reported earlier.

### Where do the errors fall? Top-20 % most uncertain windows, threshold from valid

`combined_lr` is a logistic error predictor fitted **on valid only**. Its features are the
ensemble score std, the entropy of the mean P(light), the distance to the threshold, empty
slots in the window and the scene-difficulty score (from frames). Its valid numbers are
in-sample.

| Signal | test: errors captured | test: error rate uncertain / confident | test AUROC(error) | CARLA: errors captured | CARLA AUROC |
|---|---:|---:|---:|---:|---:|
| random | 20 % | 8.1 % / 8.1 % | 0.48 | 24 % | 0.53 |
| distance to threshold | 34 % | 13.6 % / 6.8 % | 0.47 | 28 % | 0.36 |
| ensemble std | 31 % | 12.8 % / 7.0 % | 0.67 | 57 % | 0.93 |
| entropy of P(light) | 38 % | 15.5 % / 6.3 % | 0.72 | 59 % | 0.95 |
| empty slots in window | 18 % | 7.3 % / 8.3 % | 0.21 | 22 % | 0.39 |
| scene (dark / blur) | 23 % | 9.3 % / 7.8 % | 0.03 | 22 % | 0.46 |
| **combined_lr** | **59 %** | **23.8 % / 4.2 %** | **0.77** | **59 %** | **0.95** |

The "errors captured" column overstates usefulness; see the second safety finding below.

Valid (in-sample for `combined_lr`): 57 % captured, error rate 35.7 % / 6.6 %.
Antigravity's numbers (67–71 %) used split-specific thresholds; with the valid threshold,
test capture is 59 %.

**First safety finding:** on test, the top-20 % bucket holds 93 % of the false positives
but only **5 % of the false negatives** (valid 78 % / 2 %; CARLA 71 % / 0 %). Missed
emergency vehicles are *confident* misses: low score, members agree, P(light) far from
0.5. Uncertainty cannot recover missed vehicles.

**Second safety finding: the bucket over all windows mostly re-detects alarms.** It also
holds 80 % of the *correct* alarms on test (73 % valid). The test error capture of 59 %
mainly says "false positives are positives". The question that matters for a safe mode is
whether uncertainty separates false alarms from true alarms *among the alarms*:

| Among predicted alarms (threshold 0.11) | valid | test | CARLA test |
|---|---:|---:|---:|
| alarm windows / precision | 996 / 65 % | 980 / 79 % | 318 / 5 % |
| AUROC false-vs-true alarm: ensemble std | 0.28 | **0.19** | 0.34 |
| AUROC: entropy of P(light) | 0.37 | 0.27 | 0.39 |
| AUROC: distance to threshold | 0.62 | **0.73** | 0.57 |
| AUROC: scene (dark / blur) | 0.53 | 0.04 | 0.05 |
| AUROC: combined_lr | 0.55 | 0.74 | 0.63 |
| top 20 % of alarms by combined_lr (cut 0.80 from valid): share of alarms | 20 % | 18 % | 36 % |
| … false-alarm windows caught | 24 % | **39 %** | 37 % |
| … true-alarm windows delayed | 18 % | **13 %** | 7 % |
| precision confident / caution | 67 % / 60 % | 84 % / 55 % | 7 % / 1 % |

* **Ensemble disagreement and P(light) entropy rank false alarms as more certain than
  true alarms** (AUROC < 0.5 on all three sets). The windows that wrongly fire are ones
  all five members agree on, e.g. a civilian vehicle with flicker-like reflections. The
  ensemble therefore adds no useful epistemic signal for the safe mode on real data.
* The best single signal is the plain distance of the score to the threshold (no
  ensemble needed). On valid, `combined_lr` barely separates false from true alarms (0.55);
  it was fitted on all windows, not on alarms. Test (0.74) looks better than valid, so
  treat the test operating point (39 % / 13 %) as optimistic.

Other observations:

* **Empty slots and scene difficulty predict errors in the wrong direction on real data**
  (AUROC 0.21 and 0.03). Real errors happen in full windows of bright, sharp daytime clips
  (busy intersections), not at night. The logistic model learns a small negative weight
  for scene difficulty. The darkness/blur score is still worth keeping for CARLA-like
  weather, but not as an alarm brake on its own.
* **CARLA weather groups** (window error rate; share of windows in the global top-20 %):

  | weather | windows | error rate | in uncertain bucket |
  |---|---:|---:|---:|
  | dusk | 114 | **57 %** | 46 % |
  | sun_glare | 163 | **52 %** | 49 % |
  | night | 278 | 38 % | 10 % |
  | rain | 28 | 29 % | 18 % |
  | night_rain | 91 | 21 % | 18 % |
  | storm | 235 | 17 % | 6 % |
  | cloudy | 183 | 17 % | 14 % |
  | clear | 54 | 17 % | 13 % |

  Uncertainty flags the dusk and sun-glare failures, but not the night failures (38 %
  errors, only 10 % flagged). The scene score is 0 for sun glare: it measures darkness and
  blur, not over-exposure. A glare/over-exposure statistic is a cheap follow-up.

### Safe mode (code + doc)

`ev_pipeline/safe_mode.py` (tests: `tests/test_safe_mode.py`) is independent of the runtime
and of `EdgeConfig`; nothing in the default pipeline calls it yet. Per track and decision
step it maps (alarm, score, threshold, uncertainty, scene score, confirmation from a second
source) to one controller request:

| Request | When | Controller action |
|---|---|---|
| `PREEMPT` | alarm, uncertainty < `u_high`, scene not degraded; **or** an uncertain alarm confirmed by a second source (second camera, V2X, siren detector, operator) | normal preemption: clearance, then priority green for the emergency approach |
| `CAUTION` | alarm with uncertainty ≥ `u_high` or scene score ≥ 0.7 | **no priority green**; extend the all-red clearance of the next phase change by `all_red_extension_s` (2 s) and request confirmation. Confirmed within `confirm_timeout_s` (4 s) → `PREEMPT`. Otherwise the request lapses and is logged (`preempt_on_timeout=True` honours it instead, for sites where a miss is judged worse) |
| `CONFIRM` | no alarm, score ≥ 0.6 × threshold and uncertainty ≥ `u_high` | no signal change; a confirmation request only, so a second source can still trigger priority |
| `NONE` | otherwise, and always during a **sensor fault** (no frame for 1 s) | fixed-time plan; a fault is reported, the detector never preempts |

* `UncertaintyEstimator.from_report()` loads the `combined_lr_model` weights from the
  evaluator report. Fitted on valid: coefficients (std, entropy, margin, gap, scene) =
  (−3.21, 6.63, 4.80, 1.10, −0.36), intercept −3.50, threshold 0.11.
  `u_high = 0.80`, the q80 of `combined_lr` over the **valid alarm windows** (default
  in `SafeModeConfig`). The q80 over all valid windows (0.73) would send most alarms to
  `CAUTION`; see the second safety finding.
* Since ensemble disagreement does not flag false alarms, a single-model deployment can
  use the distance to the threshold plus P(light) entropy and get about the same
  separation. Refit the weights on that model's own scores first.
* The weights belong to the window-level ensemble. With tcn_lab alone, `ens_std = 0`, and
  the model must be refitted on tcn_lab's own score.
* Expected effect (window level, test): 18 % of the alarm windows become `CAUTION`; these
  hold 39 % of the false-alarm windows and 13 % of the true ones. A true alarm in
  `CAUTION` is delayed until a confirmation arrives or the 4 s timeout passes. Clip-level
  effects (hysteresis, time to alarm) were not measured.
* Per the finding above, `CONFIRM` will rarely catch a real miss. Do not count on it; the
  practical value of the safe mode is turning a share of the false preemptions into a
  short all-red extension plus a confirmation request.

### Clip-level replay (proxy) — `training/sim_safe_mode.py`

A full end-to-end run would need OpenVINO exports of all five members and five detector
passes. Instead, the cached tracker output and per-track features are replayed instead:
every 15 fps track sample becomes one temporal update. The same grid and objective as
`tune_decision search` tune the hysteresis on valid, and test is run once. Result:
`reports/overnight_20261202_analysis/c3_safe_mode_sim.json`.

| Config (hysteresis tuned on valid) | valid recall | valid neg. FA clips | valid lights-off FA | test recall | test neg. FA clips | test lights-off FA | test median time to alarm |
|---|---:|---:|---:|---:|---:|---:|---:|
| ensemble, thr 0.35 / attack 1 / release 5 / min_updates 4 | 81 % | 27 % (3/11) | 1/3 | 67 % (20/30) | 8 % (1/12) | 1/2 | 1.92 s |
| + safe mode, `CAUTION` lapses (no 2nd source) | 69 % | **0 %** | 1/3 | **53 %** (16/30) | 8 % (1/12) | 1/2 | 2.13 s |
| + safe mode, preempt after 4 s timeout | 69 % | 9 % | 1/3 | 53 % | 8 % | 1/2 | 2.13 s |
| tcn_lab replayed the same way | 0 % | 0 % | 0/3 | 0 % | 0 % | 0/2 | — |

* **The proxy is not faithful to the runtime.** tcn_lab gives 73 % recall / 0 % FA in the
  real end-to-end evaluation but 0 % recall in this replay: no threshold separates
  its positive clips from intersection clips on the cached features. The likely cause is a
  difference between the cached flash features and the runtime photometry
  (`flash_legacy.py`); this was not investigated tonight. Only the comparison
  *ensemble vs ensemble + safe mode* is meaningful.
* On test, the safe mode **costs 4 of 30 positive clips and removes no false alarm**. The
  one false-alarm intersection clip and the lights-off clip still fire with confident
  scores, as the window analysis predicted. On valid, where the uncertainty model was
  fitted, it removes all three intersection false alarms. With 12 negative and 2
  lights-off test clips, the test numbers cannot show a benefit either way.
* The timeout variant only differs on valid: most `CAUTION` periods end before 4 s.
* **Recommendation:** do not deploy the safe mode as an automatic alarm brake on this
  evidence. Use `CAUTION` as an *advisory* (all-red extension plus a confirmation request
  sent alongside a normal preemption), or gate it on a second source that actually
  exists at the junction.

### Not done in c3

* No true end-to-end evaluation with the full detector; the replay above is a proxy that
  fails for tcn_lab.
* MC dropout was not tried; a 5-seed ensemble was chosen because it was already trained.
* No per-frame scene statistics in the runtime: the evaluator uses per-clip statistics from
  8 frames.

## Reproduce

```bash
PY=../LAmki_local_AI/.venv/bin/python   # from the repo root, OCL_ICD_VENDORS=/nonexistent PYTHONPATH=.
$PY training/probe_banding.py --data ../dataset_ujednolicony --tracks ../cache/tracks --out ../cache/c1_banding
$PY training/flash_signature.py extract --tracks ../cache/tracks --out ../cache/night_analysis/c2_grids_v2
$PY training/flash_signature.py evaluate --grids ../cache/night_analysis/c2_grids_v2 --classes emergency,warning,none --report ../cache/night_analysis/c2_signature_v2.json
$PY training/flash_signature.py freq-check --grids ../cache/night_analysis/c2_grids_v2 --report ../cache/night_analysis/c2_freq_check.json
$PY training/flash_signature.py external --grids ../cache/night_analysis/c2_grids_v2 --ext-manifest ../cache/night_analysis/wl/manifest.csv \
    --ext-grids ../cache/night_analysis/wl/grids --report ../cache/night_analysis/c2_external.json   # tracks: training.extract_tracks --manifests wl/manifest.csv
$PY training/flash_signature.py mine-turn --grids ../cache/night_analysis/c2_grids_v2 --out ../cache/night_analysis/c2_turn_v2 --top 40
$PY -m training.sim_safe_mode --ckpts ../cache/c3_ens/temporal_tcn_s{1,2,3,4,5}.pt --ref models/temporal_tcn_lab.pt \
    --uncertainty-report reports/overnight_20261202_analysis/c3_uncertainty_v2.json --features ../cache/seq_feats \
    --out ../cache/night_analysis/c3_safe_mode_sim.json
$PY -m training.eval_c3_uncertainty --ckpts ../cache/c3_ens/temporal_tcn_s{1,2,3,4,5}.pt --ref models/temporal_tcn_lab.pt \
    --seq ../cache/quality_runs/20261201_1628/seq --carla-root ../dataset_syntetyczny/carla_500 \
    --carla-tracks ../cache/carla_tracks --carla-features ../cache/carla_feats --out ../cache/night_analysis/c3_uncertainty_v2.json
```

The result JSONs used in this report are copied to `reports/overnight_20261202_analysis/`.
