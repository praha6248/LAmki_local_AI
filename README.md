# LAmki Local AI — Emergency Vehicle Detection

Real-time detection of **active** emergency vehicles (flashing lightbars) in dashcam
video, running entirely on local Intel hardware (CPU / iGPU / NPU). No cloud inference.

**Core idea:** "active emergency vehicle" is a *temporal signature*, not a visual class.
The detector tells us *where to look*; the decision is made in the time domain.
Consequence: works on unmarked police cars, cannot shortcut-learn on vehicle appearance,
and requires **no training** — only threshold calibration on a validation set.

## Output

Annotated MP4 with an FPS overlay, plus one JSON object per frame (JSONL):

```json
{
  "frame_id": 412,
  "timestamp_ms": 13733,
  "emergency_active": true,
  "vehicles": [{
    "box_2d": [820, 310, 1104, 528],
    "confidence": 0.94,
    "lightbar_box_2d": [905, 318, 1021, 344],
    "track_id": 7
  }],
  "fps": 52.1
}
```

`emergency_active` is `true` only when a vehicle with **actively flashing** lights is
present. `vehicles` is empty otherwise.

---

## Requirements

| | |
|---|---|
| OS | Linux (tested on MX Linux / Debian) |
| Python | 3.11 (managed by `uv`, no system install needed) |
| Hardware | Intel CPU; iGPU and NPU optional but used when present |
| Disk | ~6 GB for dependencies |

System packages for iGPU inference and hardware video decode:

```bash
sudo apt install -y intel-opencl-icd intel-media-va-driver-non-free ffmpeg
```

NPU support needs extra drivers — not required yet, see *Roadmap*.

---

## Setup

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

### 2. Clone and sync

```bash
git clone <repo-url> && cd LAmki_local_AI
uv sync
```

`uv sync` reads `uv.lock` and builds `.venv` with exact pinned versions.
It also downloads Python 3.11 if needed — nothing is installed system-wide.

### 3. Verify

```bash
uv run python -c "import openvino as ov; print(ov.Core().available_devices)"
```

Expected: `['CPU', 'GPU']` — or `['CPU', 'GPU', 'NPU']` once NPU drivers are in place.
`['CPU']` alone means the iGPU compute driver is missing (see *Troubleshooting*).

```bash
uv run python -c "import cv2, ultralytics, scipy, sklearn, yaml; print('deps OK')"
```

---

## Running

> **Status: phase 1 in progress.** The CLI below is the target interface.
> `src/` modules are currently stubs — see *Roadmap* for what works today.

```bash
uv run python run.py --input data/raw/clip.mp4 \
                     --output outputs/clip_annotated.mp4 \
                     --json outputs/clip.jsonl
```

| Flag | Meaning |
|---|---|
| `--input` | source MP4 (required) |
| `--output` | annotated MP4 (optional) |
| `--json` | per-frame JSONL (optional) |
| `--config` | config file, default `configs/default.yaml` |
| `--device` | override detector device: `CPU`, `GPU`, `NPU`, `AUTO` |

---

## Configuration

Everything tunable lives in `configs/default.yaml` — thresholds, window sizes, ROI
geometry, device assignment. **Do not hardcode thresholds in `src/`**: they get
re-tuned dozens of times against the validation set, and a change you cannot
diff is a change you cannot undo.

Key knobs:

| Key | What it controls |
|---|---|
| `detector.conf` | detection threshold — deliberately low (0.20); recall beats precision here, because a spurious box is filtered out by the absence of flicker, while a missed vehicle is a missed alert |
| `detector.every_n_frames` | run detection every Nth frame; tracker interpolates in between |
| `photometry.baseline_window` | frames in the rolling median that defines "normal" brightness |
| `temporal.t1/t2/t3_window` | the three cascade windows (alert / confirm / high confidence) |
| `decision.attack_*` / `release_*` | asymmetric hysteresis |

---

## Project structure

```
configs/default.yaml     all thresholds and device assignment
src/
  decode.py              MP4 -> frames (VA-API hardware decode)
  detect.py              YOLO11n via OpenVINO
  track.py               ByteTrack, stable track IDs
  state.py               per-track ring buffers
  photometry.py          path B: adaptive HSV flash features (every frame)
  embedder.py            path A: appearance prior (optional, every 10th frame)
  temporal.py            three-window cascade
  decision.py            hysteresis + false-positive gates
  lightbar.py            lightbar_box_2d from temporal mask union
  annotate.py            boxes, FPS, live flash waveform
  writer.py              JSONL + video encoder
  pipeline.py            orchestration
tools/
  dump_tracks.py         dump per-track features to CSV for analysis
  label_tool.py          label active-light frame ranges
  evaluate.py            F1, TTAL, false-positive rate
  benchmark.py           FPS across CPU / iGPU / NPU / hybrid
  export_ov.py           PyTorch -> ONNX -> OpenVINO IR -> INT8
data/
  raw/                   source clips          (gitignored)
  dumps/                 extracted features    (gitignored)
  labels/                ground truth          (COMMITTED - not reproducible)
  calib/                 INT8 calibration set  (gitignored)
```

---

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Project skeleton, locked dependencies | **done** |
| 1 | End-to-end pipeline: decode, detect, track, annotate, JSONL | in progress |
| 2 | Validation set: 15–25 positive clips + 15–25 trap clips | |
| 3 | Adaptive photometry, temporal cascade, gates, calibration | |
| 4 | INT8 export, device placement, async inference, benchmark | |
| 5 | `lightbar_box_2d`, appearance prior, DL Streamer branch | |

Phases 1–3 constitute a complete, competitive solution. Phase 4 buys throughput;
phase 5 buys bonus points. **Do not optimize before phase 3 passes** — three of the
four KPIs depend on the temporal logic, not on speed.

### Phase 3 checkpoint (do not skip)

Before writing any classifier, plot `flash_score` over time for four cases:
an active lightbar, a turn signal, a brake light, and a reflection on wet asphalt.
**If those four traces are not visibly different to the naked eye, fix the features
first.** No classifier recovers information that is not in the plot. This takes
15 minutes and validates the entire premise of the project.

---

## Conventions

- **Code, comments, docstrings, log messages and commit messages: English.**
- **Never activate `.venv` manually.** Use `uv run <cmd>`; it enters the locked
  environment and re-syncs if the lock changed. Manual activation plus pyenv is
  the single most common way to break this setup.
- `uv.lock` is committed. `uv add <pkg>` to add a dependency, never `pip install`.
- `data/labels/` is committed; everything else under `data/` is not.

Lint and test:

```bash
uv run ruff check .
uv run pytest
```

---

## Troubleshooting

**`uv: command not found`**
PATH is missing `~/.local/bin`:
```bash
source $HOME/.local/bin/env
```

**`pyenv: version '3.11' is not installed`**
pyenv and uv both read `.python-version`. This repo deliberately has no such file;
if one appears, delete it. The underlying cause is usually a stale `.venv`
activation — open a fresh shell and use `uv run`.

**`available_devices` shows only `['CPU']`**
Missing iGPU compute runtime:
```bash
sudo apt install -y intel-opencl-icd
```

**`NPU` missing from `available_devices`**
Expected for now. Needs `intel-driver-compiler-npu`, `intel-level-zero-npu`
and a kernel with `intel_vpu`. Scheduled for phase 4.

**`failed to read from file README.md: stream did not contain valid UTF-8`**
uv tried to build the project as a package. This repo sets `package = false`
in `[tool.uv]` precisely to avoid that — verify it is still there.

**Low FPS**
Check in this order: software video encoding (biggest single cost), then
synchronous inference, then `detector.every_n_frames`. Inference device choice
is usually *not* the bottleneck.
