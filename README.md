# LAmki – RESCUE LENS

LAmki analizuje nagrania drogowe i zgłasza dwa osobne alarmy: **pojazd uprzywilejowany**
i **włączone światła ostrzegawcze**. Aplikacja i CLI używają wariantu **A z modelem tcn_lab**.

## Uruchomienie

Z katalogu repozytorium, w środowisku z zależnościami z `requirements.txt`:

```bash
python -m src.evd.app
python -m ev_pipeline data/video.mp4 --no-display --json output/video.jsonl

# Intel DL Streamer backend (GStreamer + OpenVINO C++ elements, same decision logic)
python -m ev_pipeline data/video.mp4 --backend dlstreamer --zero-copy --no-display --json output/video.jsonl
python -m ev_pipeline data/video.mp4 --backend dlstreamer --zero-copy --print-gst-pipeline
```

Aplikacja zapisuje wyniki w `output/app/`. CLI zapisuje je domyślnie w `output/`.
Do szybkiej próby dodaj `--max-frames 120`. Opcja `--no-video` zapisuje sam raport,
a `--realtime` utrzymuje tempo nagrania przy podglądzie.

<details>
<summary>Uruchomienie w Dockerze</summary>

Skopiuj nagranie do `data/`:

```bash
docker compose run --rm pipeline data/video.mp4 --no-display

# Intel DL Streamer container (VA-API zero-copy on Intel iGPU / NPU)
docker compose -f docker-compose.dlstreamer.yml run --rm dlstreamer \
  data/video.mp4 --backend dlstreamer --zero-copy --no-display --json output/video.jsonl
```

Na Linuksie aplikację okienkową można uruchomić przez X11:

```bash
xhost +local:docker
docker compose -f docker-compose.evd.yml -f docker-compose.gui-linux.yml run --rm evd
```

Na Windows do uruchomienia aplikacji służą `scripts/run_app.bat` i `scripts/run_app_docker.bat`.
Wariant Docker wymaga Docker Desktop z WSLg.

</details>

## Jak działa wariant A

1. YOLO11n INT8 wykrywa pojazdy. ByteTrack utrzymuje ich ślady między klatkami.
2. Dla każdego śladu pipeline pobiera cechy obrazu i migania z docelową częstotliwością 15 próbek/s.
   TCN zaczyna ocenę po 8 próbkach i korzysta z okna do 16 próbek.
3. Alarm **pojazdu uprzywilejowanego** może się włączyć od pierwszej oceny typu wynoszącej co najmniej 0,85.
   Alarm **włączonych świateł** ma własny próg 0,55 i czeka na co najmniej 4 oceny TCN dla danego śladu.
   Każdy alarm wygasa po 12 kolejnych ocenach poniżej jego progu albo po zniknięciu śladu.
4. W GUI ramka i nazwa typu pojazdu pojawiają się tylko przy aktywnym alarmie pojazdu i bieżącej ocenie
   co najmniej 0,85. Alarm świateł ma własny wiersz na osi czasu i działa także wtedy, gdy podgląd nie rysuje ramki.

Raport klatkowy zawiera pola `emergency_vehicle_detected` i `warning_lights_detected`.
Pole `emergency_active` nadal oznacza alarm łączny używany przez wcześniejsze integracje.
Raport z aplikacji podaje pierwszy moment i przedziały każdego z dwóch osobnych alarmów.

## Wyniki walidacji

| Alarm na valid | Wykryte klipy | Mediana od początku klipu | Fałszywe alarmy |
|---|---:|---:|---|
| Pojazd, próg 0,85 | 25/30 | 0,93 s | 3/11 w zwykłym ruchu |
| Światła, próg 0,55 | 18/27 | 1,97 s | 0/11 w zwykłym ruchu, 1/3 przy wyłączonych światłach |

Czasy obejmują okres od początku klipu do alarmu, w tym pojawienie się i śledzenie pojazdu.
Przyspieszenie zbierania próbek zwiększyło liczbę fałszywych alarmów w teście alarmu łącznego,
więc ustawienia domyślne pozostają przy 8 próbkach i 15 próbkach/s.
Progi osobnych alarmów dobrano na zbiorze `valid`.

## Etykietowanie, trening i ewaluacja

Zbiór `dataset_ujednolicony/` znajduje się obok repozytorium. Skrypty używają projektowego `.venv`
z zależnościami z `requirements-train.txt`.

1. Uruchom narzędzie do etykiet.

## Intel DL Streamer backend

This branch adds a parallel **Intel DL Streamer** execution engine (`--backend dlstreamer`) alongside the existing Python/OpenCV pipeline (`--backend python`, still the default), sharing one stateful temporal decision module ([`ev_pipeline/decider.py`](ev_pipeline/decider.py)).

### What is preserved vs. offloaded to C++ GStreamer

| Workflow stage | `--backend python` (existing) | `--backend dlstreamer` (added) |
|---|---|---|
| Labelling, training & `lamki-quality` ([`training/`](training/)) | Used directly | **Unchanged (100 % reused)** — newly exported `.xml` weights work immediately |
| OpenVINO IR weights ([`models/`](models/)) | `yolo11n_vehicle_ft.xml`, `student_int8.xml`, `temporal_tcn_lab.xml` | **Same `.xml` / `.bin` weights** + [`dlstreamer/model_proc/`](dlstreamer/model_proc/) JSON descriptors (dynamic `[1..32]` student copy generated automatically for CPU/GPU) |
| Decode & colour conversion | OpenCV `VideoCapture` -> BGR NumPy in CPU RAM | `decodebin3 ! vapostproc ! video/x-raw(memory:VASurface)` (**zero-copy on iGPU**) |
| Vehicle detection & NMS | `YoloDetector` + `cv2.dnn.NMSBoxes` in Python | **`gvadetect`** (`yolo_v8` C++ parser, `vaapi-surface-sharing` on `GPU`) |
| Multi-object tracking | `BYTETracker` (`ultralytics`) in Python | **`gvatrack`** (`short-term-imageless` in C++) |
| Crop resize & embedding | `letterbox_batch` + static batch 8 in Python | **`gvaclassify`** (`inference-region=roi-list`, hardware crop + batching on `NPU`/`GPU`) |
| 16-frame window, TCN, hysteresis & light-bar hull | `EmbeddingTemporalDetector` (`buffer_ttl_s=1.0`) | **`TrackTemporalDecider` with the same rules (parity test)** called inside **`gvapython`** ([`ev_pipeline/dlstreamer/gva_temporal.py`](ev_pipeline/dlstreamer/gva_temporal.py)) |
| Overlay, MP4 encode & telemetry | `annotate_frame` + `VideoSink` / `JsonMetadataWriter` | **`gvawatermark ! vah264enc`**, `JsonMetadataWriter` and **`gvametapublish`** (MQTT / Kafka) |
| RESCUE LENS desktop GUI ([`src/evd/app.py`](src/evd/app.py)) | `GuiPipeline` (`--backend python`) | **Unchanged** (standalone [`Dockerfile.evd`](Dockerfile.evd) also fixed to copy `ev_pipeline`) |

### Generated GStreamer topology (`--zero-copy`)

```text
filesrc / urisourcebin ! decodebin3 ! vapostproc ! video/x-raw(memory:VASurface)
  ! gvadetect   model=yolo11n_vehicle_ft.xml model-proc=yolo11n_vehicle_ft.json device=GPU pre-process-backend=vaapi-surface-sharing
  ! gvatrack    tracking-type=short-term-imageless
  ! gvaclassify model=student_int8.xml model-proc=student_embed.json device=NPU inference-region=roi-list reclassify-interval=2 batch-size=8 pre-process-backend=vaapi-surface-sharing
  ! gvapython   module=ev_pipeline/dlstreamer/gva_temporal.py class=GvaTemporalDecider
  ! gvametaconvert ! gvametapublish method=mqtt ...   (optional: --mqtt-address host:1883)
  ! gvawatermark ! vah264enc ! h264parse ! mp4mux ! filesink
```

For multi-camera intersections, `build_multistream_gst_pipeline()` in [`ev_pipeline/dlstreamer/pipeline.py`](ev_pipeline/dlstreamer/pipeline.py) attaches `model-instance-id=lamki_yolo` and `model-instance-id=lamki_student` so $N$ RTSP feeds share one compiled detector on iGPU and one compiled student embedder on NPU.

### Verification and Python-stage overhead (OpenVINO 2026.5, `1280x720`, 2 tracked vehicles)

* **Decision parity:** `TrackTemporalDecider` (DL Streamer) implements the same rules as `EmbeddingTemporalDetector` (separate vehicle / warning-light alarms, occlusion retention, roof baseline); `tests/test_dlstreamer.py` checks matching per-track `score`, `updates` and active alarms within `< 1e-6` while retaining 16-frame track buffers across short 1.0 s detector dropouts (`buffer_ttl_s = 1.0`).
* **CPU / memory mapping overhead of `GvaTemporalDecider` (`gvapython`):**

| `GvaTemporalDecider` mode | Median CPU time / frame | p95 CPU time / frame | Host pixel buffer maps (`200` frames) |
|---|---:|---:|---:|
| Hybrid (`hsv_flash=True`, sampled at 15 Hz) | 0.63 ms | 1.78 ms | 100 / 200 (unsampled frames skipped) |
| Zero-copy (`--zero-copy`, `VASurface` tensors only) | **0.25 ms** | **0.53 ms** | **0 / 200** (no GPU->CPU DMA readback) |

## Label clips, train and evaluate

This workflow uses the sibling `dataset_ujednolicony/` directory and the repo’s `.venv`.

1. Open the labelling window.

   ```bash
   .venv/bin/python -m training.label_lights --data ../dataset_ujednolicony --splits test valid
   ```

   Klawisze **1–4** wybierają światła włączone, wyłączone, mieszane lub nieokreślone. **S** zmienia
   tempo, **Spacja** zatrzymuje odtwarzanie, **←/→** przewijają klatki w pauzie, **Backspace**
   wraca do poprzedniego klipu, a **N** pomija. Etykiety zapisują się w `labels/light_state_long.csv`.

2. Na Linuksie zainstaluj usługę raz. Potem kliknij **Uruchom douczanie i testy** albo uruchom usługę
   z terminala.

   ```bash
   scripts/systemd/install.sh
   systemctl --user start --no-block lamki-quality
   journalctl --user -u lamki-quality -f
   ```

3. Wyniki są w `reports/runs/<timestamp>/summary.md`. Usługa składa okna z etykietami, trenuje
   kandydata TCN, eksportuje go do OpenVINO, stroi alarm łączny na `valid` i porównuje modele na `test`.
   Wyszukiwanie trudnych przykładów korzysta z wdrożonego `tcn_lab`. Kandydat otrzymuje pliki
   `models/temporal_tcn_lab_candidate.*`, a aplikacja ładuje `models/temporal_tcn_lab.*`.

Szybkie sprawdzenie pełnej ścieżki, z jedną epoką:

```bash
.venv/bin/python -m training.quality_run --smoke
```

Ewaluacja alarmu łącznego dla wdrożonego modelu:

```bash
.venv/bin/python -m training.evaluate_e2e --data ../dataset_ujednolicony --out reports/tcn_lab_eval.json
```
