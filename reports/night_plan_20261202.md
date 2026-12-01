# Night plan 2026-12-01 → 02: state and handoff

Written so that another model or session can take over any part of the overnight work.
State as of 2026-12-01 ~22:30 CET. Deadline: all results by **08:00 CET 2026-12-02**.

## Standing rules (from the user)

- Code changes go to `main` immediately (other people work on the repo). Rebase on `origin/main`; never force-push.
- Model / default changes (`EdgeConfig`, default weights in `models/`) only after verification **and** the user's approval. Candidates stay untracked.
- `main` keeps a single method (`tcn_lab`).
- English docstrings. **Never** add `Co-Authored-By` or "Generated with Claude Code" lines to commits or PRs.
- Downloads: approved by the user for lights-off videos and for an Omniverse / Isaac Sim install (official NVIDIA sources, keep ≥50 GB free). No bypassing bot protection / CAPTCHAs. Never put the user's name or email in requests to external services (generic User-Agent).
- The main checkout `/home/natalia/Desktop/lamki/LAmki_local_AI` is on branch `feature/carla-closed-loop` and is shared. Do not switch its branch or commit there. Work in your own worktree (`git worktree add …`). Weights live in `LAmki_local_AI/models/` (pass `--models`).

## Environment

- Data `../dataset_ujednolicony`, caches `../cache` (tracks `../cache/tracks`, features `../cache/seq_feats*`), CARLA dataset `../dataset_syntetyczny/carla_500` (features `../cache/carla_feats`), generator `../generator_syntetyczny` (not git), downloaded lights-off clips `../dataset_pobrane/lights_off/` (data only, read with `python -I`).
- Env: `OCL_ICD_VENDORS=/nonexistent PYTHONPATH=<worktree>`, venv `LAmki_local_AI/.venv`. CARLA client `~/carla/venv`, server via `run_batch.start_server/stop_server`.
- Long jobs: `systemd-run --user --unit=<name> …`, wait with `while [[ $(systemctl --user is-active <name>) =~ ^(active|activating)$ ]]; do sleep 30; done`.
- Never `pkill -f` with a pattern that matches your own shell command (it kills the shell).
- Hardware: 16 cores, 31 GB RAM, RTX 5060 Ti 16 GB; a CARLA server uses ~11 GB VRAM tonight (shared with the closed-loop session, do not stop it).

## Evaluation protocol (do not deviate)

1. Tune decision parameters on real valid: `python -m training.tune_decision record …` then `search` (`--min-threshold 0.2` for `tcn2d`-like models).
2. Real test once: `python -m training.evaluate_e2e --custom NAME:temporal:det:thr:attack:release:min_updates`.
3. CARLA separately: `python -m training.evaluate_carla --carla ../dataset_syntetyczny/carla_500 --split test --custom …`.
Reference script: `../cache/flash_exp/run_ext_eval.sh`.

## Baseline and results so far

| Model | Valid recall | Test recall | Test FA intersections | Test FA lights off | Time to alarm |
|---|---|---|---|---|---|
| `tcn_lab` (default) | 74 % | **73 %** | 0 % | 1/2 | 1.53 s |
| `tcn` 12-D flash (`tcn_ext_candidate`) | 70 % | 73 % | 8 % (1/12) | 1/2 | 1.84 s |
| `tcn2d` 12-D flash (`tcn2d_ext_candidate`) | 67 % | 40 % | 8 % (1/12) | 0/2 | 2.77 s |
| `tcn2d` 6-D | – | 30 % | – | – | – |
| `tcn` + CARLA (share 0.15, boosted beacons) | 70 % | 67 % | 0 % | 1/2 | 1.27 s |

12-D results: `../cache/flash_exp/ext/` (`valid_*_tuning.json`, `e2e_test.json`; `carla_test.json` still running as unit `lamki-flash-ext-eval`). Nothing beats `tcn_lab`; defaults unchanged. Conclusion: the threshold-based flash signal is the bottleneck, so the threshold-free flicker grid (a1) is the main bet. Earlier details: `reports/carla_experiments.md`.

## Sessions and their items

| Session (id) | Items | Output |
|---|---|---|
| "Nocna sesja: sygnał migania, V2X, ETA, XAI" `local_d1984381-ae82-4b0c-bc62-37a387d85ff6` (name `lamki-overnight`) | a1 → d1 → a4 → a3 → b4 → b5, plus checking the downloaded clips | `reports/overnight_20261202.md` by 08:00 (also links the three reports below) |
| "Noc: closed loop CARLA + MQTT + ETA + zielona fala" `local_e309fd9a-fba2-4467-847e-6804491150a1` | b1, b2, c2 corridor; branch `feature/carla-closed-loop` only, never merged to main | `reports/overnight_20261202_closedloop.md` by 07:30 (copy on main) |
| "Noc: Blender + Omniverse syntetyczne zbliżenia" `local_e9546bc0-cfb3-4871-bff6-b306b774312f` | d2, e1 | `reports/overnight_20261202_render.md` by 07:30 |
| "Noc: rolling shutter, sygnatura błysku, niepewność" `local_f2f493d0-de7c-4dad-b3ca-9c968671458b` | c1, c2 classification, c3 | `reports/overnight_20261202_analysis.md` by 07:30 |

A scheduled task `lamki-overnight-resume` (every 30 min until 08:30) resumes any of these sessions that stopped (e.g. usage limit).

## Item definitions

- **a1 Threshold-free flicker grid.** Upper 60 % of the track box as a 2×8 grid of mean V, blue and red chroma per cell, plus the same grid from the previous video frame (30 fps information at a 15 fps window); optional 1–5 Hz band energy as a fixed DFT matmul inside `TemporalTwoStreamTCN`. Done so far: extractor `build_sequences extract --flicker-grid` (070d298), model light stream and runtime support (13bfe4b). Running: `night-assemble-grid` (sequences into `../cache/night/grid/seq`). Next: train `tcn2d` / `tcn`, window metrics (AUC, frozen-window FPR), then e2e by the protocol. **State 00:30: DONE.** Window metrics: `tcn2d`+grid+band valid AUC 0.924, frozen FPR 0 %. E2E (`../cache/night/grid/e2e/`): real test recall 57 % (tcn_lab 73 %), neg FA 1/12, lights-off FA 0/2; CARLA lights-off FA 8 % (grid without band 2.7 %). Not better than tcn_lab on recall; continued in d1/a4.
- **d1 Paired real-video augmentation.** (i) Add: paint a flashing beacon (`generator_syntetyczny/beacon_boost.py`, `paint` with `soften` and noise) on real lights-off / parked emergency tracks (`labels/light_state_long.csv` `inactive`, windows labelled 0). (ii) Remove: suppress beacons on real lights-on tracks with a temporal median or the dimmest frame of the lamp / roof ROI. Feature level (re-crop, student, flash / grid extractor), source id `paired_aug`, pairwise loss. Save a contact sheet in `reports/` before training. Goal: fewer lights-off / frozen-window false alarms without losing recall. **State 01:00: v2 verified** (`../cache/night/d1a4_v2/e2e/e2e_test.json`, tuned on valid only): v2real recall 50 %, neg FA 0/12, lights-off 0/2, TTA 1.2 s; tcnv2 80 %, 2/12, 1/2; tcn_lab 73 %, 0/12, 1/2. Large valid->test drop for tcn2d. OR rule tcn_lab + v2real worse on valid (`training/ensemble_or.py`, `../cache/night/or/`).
- **a3 Window-level light labels.** Measure how many training windows only have a clip-level label (`load_light_intervals`, `window_light`, `okna_wideo.jsonl`, `sekwencje_migania.jsonl`). Derive interval labels from the grid's 1–5 Hz energy and report agreement with the manual intervals before training with them. **State:** audit done by Codex (`../cache/night/a3_audit/results.json`): 1-5 Hz energy finds 74/96 manual positive intervals in valid, no negative intervals to measure specificity, so no automatic labels. Label loader fix `ec72d10`.
- **a4 `tcn2d` + CARLA for the light stream.** `--carla-share` 0.15 / 0.3; re-extract CARLA features with the grid (`extract_carla_grid` log in `../cache/night/`); optionally train the light stream only on CARLA. **State:** included in d1a4 v1/v2 (`--carla-share 0.2`, `carla_feats_grid`).
- **b4 Explainability.** Flicker heatmap per alarm (grid cells and frequency) as an overlay option in the CLI / app and in the closed-loop video. **State 00:10: DONE** (`cd38ad7`): `FlickerHeatmap` on `Detection`, `--flicker-heatmap` overlay in the CLI (grid cells + peak 1-5 Hz frequency, flash-mask fallback for tcn_lab), example `reports/figures/b4_flicker_heatmap_ev012.jpg`. Closed-loop video: `annotate.draw_flicker_heatmap` is ready to call, but that branch is owned by the closed-loop session.
- **b5 Self-supervised pretraining.** Pretrain the `tcn2d` light stream on unlabelled tracks (real + CARLA) with shuffled/reversed window detection or masked next-grid prediction; fine-tune and compare by the protocol. Lowest priority of the ML items. **State 01:00: DONE, negative.** Pretext order accuracy 81 %, but fine-tuned from the pretrained light stream: valid AUC 0.919 vs 0.927 from scratch (mean of 2 seeds), test 0.859 vs 0.876; not taken to e2e. `../cache/night/b5/`.
- **b1 Closed loop + MQTT + latency.** Detector decisions over MQTT, signal-controller subscriber switches CARLA lights; latency chain (beacon on → visible → detected → MQTT → green) and green seconds before the stop line; few seeds / weathers; outputs in `output/carla_sim/`.
- **b2 Direction and ETA** from track boxes and a configurable stop-line region; evaluate on CARLA ground truth (`status.jsonl` `ev_track`).
- **c1 Rolling-shutter LED banding.** Row-wise periodicity in the lamp ROI on beacon-on vs off vs other lights; per-frame "pulsed LED" score if visible; honest go / no-go.
- **c2 Flash signature.** Classify beacon vs amber warning vs turn signal / hazards from frequency, double flash and alternation (`ev_pipeline.labels.WARNING_VIDEO_CLASSES`); corridor of 2–3 junctions with ETA over MQTT ("green wave").
- **c3 Uncertainty and safe mode.** MC dropout or a small ensemble, P(light) entropy, track quality, night / rain; safe mode for the controller; ECE and errors in the high-uncertainty bucket (real valid / test, CARLA weather groups).
- **d2 Blender close-ups.** Procedural vehicles with emissive lamp units, flash patterns, optional rolling-shutter simulation; clips in the CARLA JSONL format in `../dataset_syntetyczny/blender_v1/`; check usefulness for the light stream.
- **e1 Omniverse / OpenUSD.** USD export of the Blender vehicles, Replicator script in `sim/omniverse/` writing the CARLA JSONL format, README; install only per the conditions above.

## Data downloads

- `../dataset_pobrane/lights_off/`: Wikimedia / other clips from the overnight session (`manifest.json`, `reports/candidate_lights_off_videos.md`); 8 more from the parent session (Coverr + 7 Pixabay) in `manifest_parent_downloads.json` with `light_state: unchecked`, still to be checked visually.
- Wikimedia retries: unit `night-dl-wiki2`, generic UA, one file at a time, 20–30 s gaps.

## Morning checklist (for whoever takes over)

1. Read the four reports and verify their claims against result files and diffs (not just the session notes).
2. Check that no session committed in the shared main checkout or on the wrong branch (`git -C LAmki_local_AI status`, `git log origin/main`).
3. Collect candidate models that beat `tcn_lab` on real test without more false alarms, and present them to the user for approval; change nothing in defaults without it.
4. Disable the scheduled task `lamki-overnight-resume` if it is still active.
