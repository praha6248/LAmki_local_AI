# aLArmki

aLArmki analizuje nagrania drogowe i wykrywa **pojazdy uprzywilejowane na
sygnale**. Wykrycie jest prawdziwe dopiero wtedy, gdy spełnione są **oba**
warunki naraz: rozpoznano *pojazd* uprzywilejowany **oraz** wykryto na nim *włączoną belkę świetlną*. Sam pojazd bez
świateł nie jest zdarzeniem, podobnie jak migające światło bez pojazdu pod nim.

Oba warunki liczone są osobno, jako dwa niezależne alarmy, więc widać, którego
brakuje. Aplikacja okienkowa i CLI używają wariantu A z modelem `tcn_lab`.

Zakres: wyłącznie samochody na sygnale.

## Szybki start

Wymagany Python >= 3.11 (< 3.14). Zależności są zadeklarowane w
[`pyproject.toml`](pyproject.toml) i zablokowane w `uv.lock`:

```bash
uv sync --extra cpu                  # runtime: pipeline + aplikacja (wheele torcha CPU)
uv sync --extra cpu --extra dev      # runtime + pytest
uv sync --extra cuda --extra train   # stack treningowy (wheele torcha CUDA 12.8)
```

`cpu` / `cuda` wybierają **wyłącznie wariant wheela torcha** — inferencja zawsze
idzie przez OpenVINO, więc na sprzęcie Intela właściwy jest `--extra cpu`, nawet
gdy używasz NPU i iGPU. Oba extras są zadeklarowane jako wykluczające się;
wybierz dokładnie jeden.

```bash
python -m src.evd.app                                    # aplikacja okienkowa (analiza przez DL Streamer)
python -m ev_pipeline data/video.mp4 --no-display --json output/video.jsonl   # bez apki

# backend Intel DL Streamer (wymaga wtyczek DL Streamer, najprościej w Dockerze, patrz niżej)
python -m ev_pipeline data/video.mp4 --backend dlstreamer --no-display
python -m ev_pipeline data/video.mp4 --backend dlstreamer --print-gst-pipeline
```

Aplikacja zapisuje wyniki w `output/app/`, CLI domyślnie w `output/`. Do szybkiej
próby dodaj `--max-frames 120`. Opcja `--no-video` zapisuje sam raport,
a `--realtime` utrzymuje tempo nagrania przy podglądzie.

## Sprzęt i urządzenia OpenVINO

Cała inferencja idzie przez OpenVINO, który wybiera pierwsze urządzenie z listy
priorytetów akceptujące dany model
([`ev_pipeline/ov_runtime.py`](ev_pipeline/ov_runtime.py)):

| Etap | Flaga | Domyślnie |
|---|---|---|
| Detektor pojazdów | `--detector-device` | `GPU,CPU` |
| Embedder cropów | `--embed-device` | `NPU,GPU,CPU` |

Detekcja na iGPU i embeddingi na NPU.
Dwóch rzeczy po stronie hosta nie załatwia instalacja pakietów Pythona:

* **NPU** — sterownik jądra `intel_vpu`, udostępniający `/dev/accel/accel0`;
* **iGPU** — compute runtime Intela (Level Zero / OpenCL), udostępniający `/dev/dri`.

Ustaw `CACHE_DIR` dla OpenVINO: bez niego NPU rekompiluje każdy model przy
każdym starcie, co dominuje czas uruchomienia.

## Architektura

```mermaid
flowchart TD
    SRC["Wejście: MP4 lub RTSP<br/><code>video_io.VideoSource</code>"]

    subgraph PY["Backend python"]
        direction TB
        DET["<b>YoloDetector</b><br/><code>yolo11n_vehicle_ft</code> INT8<br/>OpenVINO: GPU,CPU"]
        TRK["<b>VehicleTracker</b> — ByteTrack<br/><code>tracking.py</code>"]
        EMB["<b>StudentEmbedder</b><br/><code>student_int8</code><br/>OpenVINO: NPU,GPU,CPU"]
        FLS["<b>FlashAnalyzer</b> — cechy migania<br/><code>flash.py</code>"]
        LMP["<b>Detektor belki</b><br/><code>lamp_int8</code> na ROI dachu"]
        DET --> TRK
        TRK --> EMB
        TRK --> FLS
        TRK --> LMP
    end

    subgraph DLS["Backend dlstreamer — GStreamer, C++"]
        direction TB
        GVD["<b>gvadetect</b><br/>te same wagi, VA-API"]
        GVT["<b>gvatrack</b><br/>short-term-imageless"]
        GVC["<b>gvaclassify</b><br/>crop i batching na NPU"]
        GVD --> GVT
        GVT --> GVC
    end

    TCN["<b>TCN</b> <code>temporal_tcn_lab</code><br/>okno 16 próbek, 15 Hz, start po 8"]
    DEC["<b>Moduł decyzyjny</b> — histereza, okluzje<br/><code>EmbeddingTemporalDetector</code> / <code>TrackTemporalDecider</code>"]
    AND{"pojazd <b>AND</b> belka<br/>na tym samym śladzie"}

    OUT1["Podgląd i MP4<br/><code>annotate_frame</code>, <code>VideoSink</code>"]
    OUT2["Telemetria JSONL<br/><code>JsonMetadataWriter</code>, <code>gvametapublish</code>"]
    OUT3["Aplikacja RESCUE LENS<br/><code>src/evd/app.py</code> + raport"]

    SRC --> DET
    SRC --> GVD
    EMB --> TCN
    FLS --> TCN
    LMP --> TCN
    GVC --> TCN
    TCN --> DEC
    DEC --> AND
    AND --> OUT1
    AND --> OUT2
    AND --> OUT3
```

Oba backendy współdzielą wagi OpenVINO IR i ten sam zestaw reguł decyzyjnych
(`ev_pipeline/decider.py`), co pokrywa test parzystości. Różnią się tym, gdzie
wykonują pracę: backend `python` trzyma klatki w RAM CPU, a backend
`dlstreamer` schodzi do elementów C++ i z `--zero-copy` nie wychodzi z pamięci
iGPU.

## Działanie systemu

1. YOLO11n INT8 wykrywa pojazdy. ByteTrack utrzymuje ich ślady między klatkami.
2. Dla każdego śladu pipeline pobiera cechy obrazu i migania z docelową
   częstotliwością 15 próbek/s. TCN zaczyna ocenę po 8 próbkach i korzysta
   z okna do 16 próbek.
3. Alarm **pojazdu uprzywilejowanego** może się włączyć od pierwszej oceny typu
   wynoszącej co najmniej 0,85. Alarm **włączonych świateł** ma własny próg 0,55
   i czeka na co najmniej 4 oceny TCN dla danego śladu. Każdy alarm wygasa po
   12 kolejnych ocenach poniżej jego progu albo po zniknięciu śladu.
4. W GUI ramka i nazwa typu pojazdu pojawiają się tylko przy aktywnym alarmie
   pojazdu i bieżącej ocenie co najmniej 0,85. Alarm świateł ma własny wiersz
   na osi czasu i działa także wtedy, gdy podgląd nie rysuje ramki.

## Modele

| Plik w `models/` | Rola | Typowe urządzenie |
|---|---|---|
| `yolo11n_vehicle_ft_int8_openvino_model/yolo11n_vehicle_ft.xml` | detektor pojazdów (YOLO11n, INT8) | iGPU |
| `student_int8.xml` | embedder cropów (destylowany student, INT8) | NPU |
| `temporal_tcn_lab.xml` | TCN na oknie 16 próbek | CPU / NPU |
| `lamp_int8_openvino_model/best.xml` | detektor lamp na ROI dachu | iGPU / CPU |

Ścieżki są rozwiązywane w [`ev_pipeline/variants.py`](ev_pipeline/variants.py).
ROI dachu podawane detektorowi lamp to górne 70 % ramki pojazdu powiększone
o 15 % (`EmbeddingTemporalDetector._lamp_box`).

## Dotrenowanie detektorów YOLO

Oba detektory startują z gotowych wag YOLO11n (COCO) i są dotrenowywane na
dodatkowym zbiorze zebranym pod to zadanie — model nie uczy się od zera, tylko
dostraja już posiadaną wiedzę o wyglądzie pojazdów do naszej domeny.

| Model | Dodatkowy zbiór | Skrypty |
|---|---|---|
| detektor pojazdów | zbiory publiczne (EVdet, BDD100K) sprowadzone do jednej klasy `vehicle` plus oznaczone klatki własnych nagrań | [`training/build_det_dataset.py`](training/build_det_dataset.py) |
| detektor lamp | ręcznie oznaczone lampy z nagrań, zbiór Roboflow i klipy syntetyczne z CARLA, wycięte do ROI dachu | [`training/build_lamp_carla.py`](training/build_lamp_carla.py), [`training/train_lamp_detector.py`](training/train_lamp_detector.py) |


Gotowe wagi (`best.pt`) są walidowane na wydzielonych podziałach, a następnie
eksportowane do OpenVINO INT8 ([`training/export_openvino.py`](training/export_openvino.py)),
czyli do formatu używanego w pipeline.

## Wyniki walidacji

...

## Zbiór danych

Całe grupy z jednego źródła mają wspólny podział, również między krótkim
i długim zestawem wideo, więc walidacja na długich klipach nie przecieka
materiałem treningowym. Etykiety pojazdu i lampy łączy ścieżka `mp4` oraz
lokalny znacznik PTS `timestamp_s`; ramki `xyxy_norm` używają kolejności
`[x_min, y_min, x_max, y_max]` znormalizowanej do 0–1. W rozszerzonych plikach
JSONL `quality=tracking_fb` oznacza ramki propagowane przez śledzenie od
pozycji oznaczonej ręcznie, a nie narysowane ręcznie.

## Syntetyczne klipy CARLA

Zbiór realny rozszerza materiał syntetyczny z symulatora **CARLA**.

Rozszerzenie wchodzi w trzech miejscach: [`training/build_lamp_carla.py`](training/build_lamp_carla.py)
dokłada ROI dachu do treningu detektora belki,
[`training/build_sequences.py`](training/build_sequences.py) dokłada okna jako
źródło `carla`, a [`training/evaluate_carla.py`](training/evaluate_carla.py)
daje osobny tor ewaluacji per grupa pokrycia i per pogoda. Klipy, w których
jednostki lamp widać na mniej niż 20 % klatek ze włączonymi światłami
(`CARLA_MIN_BEACON`), trafiają do grupy `on_weak_beacon` i są wyłączone
z recall.

Klipy z CARLA wchodzą do treningu wyłącznie przez split `train`, **wybór modelu
odbywa się na realnym `valid`**, a wyniki syntetyczne raportuje się zawsze
osobno od realnych — domena jest inna.

## Docker

Trzy niezależne stacki:

| Stack | Plik compose | Dockerfile | Serwis | Przeznaczenie |
|---|---|---|---|---|
| CLI pipeline | `docker-compose.yml` | `Dockerfile` (openvino/ubuntu24_runtime) | `pipeline` | przebiegi bez GUI |
| Aplikacja | `docker-compose.evd.yml` | `Dockerfile.evd` (intel/dlstreamer + Qt) | `evd` | okno aplikacji, analiza przez DL Streamer |
| DL Streamer | `docker-compose.dlstreamer.yml` | `Dockerfile.dlstreamer` (intel/dlstreamer) | `dlstreamer` | backend GStreamer |

```bash
export RENDER_GID=$(stat -c %g /dev/dri/renderD128)

# Backend Python: YOLO na iGPU, embedding na NPU, TCN na CPU
docker compose run --rm pipeline data/video.mp4 --no-display

# Intel DL Streamer: iGPU (dekodowanie VA-API, YOLO, kodowanie H.264) + NPU (embedding)
docker compose -f docker-compose.dlstreamer.yml run --rm dlstreamer data/video.mp4 --no-display
```

Wszystkie obrazy korzystają z iGPU i NPU. Potrzebują dostępu do `/dev/dri` i `/dev/accel`,
a `RENDER_GID` przekazuje do kontenera grupę `render` hosta (na komputerze bez NPU usuń wiersz
`/dev/accel`). Obraz `pipeline` bazuje na `openvino/ubuntu24_runtime` ze sterownikiem NPU i nowszym sterownikiem
iGPU z PPA Intela (`kobuk-team/intel-graphics`, klucz w `docker/`); zależności instaluje
`uv sync --extra cpu`. Obrazy `evd` i `dlstreamer` bazują na `intel/dlstreamer` i mają wspólne warstwy.

Stack `evd` składa się z plików nakładkowych — jeden daje dostęp do urządzeń,
drugi okno:

| Nakładka | Co dodaje |
|---|---|
| `docker-compose.linux.yml` | `/dev/dri` + `/dev/accel` (native Linux) |
| `docker-compose.wsl.yml` | `/dev/dxg` + `/usr/lib/wsl` (NPU nie jest widoczne w WSL2) |
| `docker-compose.gui-linux.yml` | gniazdo X11; wcześniej uruchom `xhost +local:docker` |
| `docker-compose.gui-windows.yml` | gniazda WSLg (Docker Desktop) |

```bash
xhost +local:docker
docker compose -f docker-compose.evd.yml -f docker-compose.linux.yml -f docker-compose.gui-linux.yml run --rm evd
```

Aplikacja okienkowa analizuje nagrania wyłącznie przez DL Streamer. W kontenerze `evd` wtyczki
DL Streamer są w obrazie; uruchomiona natywnie korzysta z kontenera `dlstreamer` (wymaga Dockera).
Nagranie wybiera się w oknie aplikacji (przeciągnięcie pliku albo okno wyboru). Na Linuksie nakładka
`docker-compose.gui-linux.yml` montuje katalog domowy oraz `/media` i `/mnt` pod tymi samymi ścieżkami
(tylko do odczytu), więc można otworzyć dowolne nagranie z komputera, np. `~/Pobrane/film.mp4`.
Widoczne są też `data/` i `test_videos/` repozytorium oraz zbiór `../dataset_ujednolicony` (`/app/dataset`).

Na Windows aplikację uruchamiają `scripts/run_app.bat` i
`scripts/run_app_docker.bat`; wariant Docker wymaga Docker Desktop z WSLg.

## Backend Intel DL Streamer

`--backend dlstreamer` to równoległy silnik wykonawczy obok pipeline'u
Python/OpenCV (`--backend python`, nadal domyślny). Oba współdzielą jeden
stanowy moduł decyzyjny, [`ev_pipeline/decider.py`](ev_pipeline/decider.py).

### Użyte technologie i modele

```text
filesrc ! decodebin3 (VA-API na iGPU) ! videoconvert ! video/x-raw,format=BGRx
  ! gvadetect   model=yolo11n_vehicle_ft.xml device=GPU threshold=0.30   (bez model-proc: metadane YOLO z IR)
  ! gvatrack    tracking-type=short-term-imageless
  ! gvapython   ev_pipeline/dlstreamer/gva_temporal.py   (embedding na NPU, cechy migania, TCN, JSON)
  ! gvawatermark displ-avgfps=true displ-cfg=hide-roi=vehicle ! gvafpscounter
  ! videoconvert ! vah264enc ! h264parse ! mp4mux ! filesink
```

| Etap | `--backend python` | `--backend dlstreamer` |
|---|---|---|
| Dekodowanie | OpenCV `VideoCapture` → BGR w RAM | `decodebin3` (VA-API na iGPU) → BGRx w RAM |
| Detekcja pojazdów | `YoloDetector` + NMS w Pythonie | **`gvadetect`** na GPU, bez model-proc (metadane Ultralytics z IR) |
| Śledzenie | `BYTETracker` (`ultralytics`) | **`gvatrack`** (`short-term-imageless`) |
| Embedding | `StudentEmbedder` na NPU | ten sam `StudentEmbedder` w **`gvapython`** (opcjonalnie `--gva-classify`) |
| Cechy migania, TCN, histereza | `EmbeddingTemporalDetector` | **`TrackTemporalDecider`** w `gvapython`, ta sama fotometria |
| Wideo i telemetria | `annotate_frame` + `VideoSink` | **`gvawatermark` + `vah264enc`**, JSON i opcjonalnie `gvametapublish` (MQTT) |

Ustawienia domyślne DL Streamera (`--det-conf 0.30`, `--threshold 0.40`) wybrano strojeniem
na długich klipach `valid` i sprawdzono na `test`; backend Python zostaje przy 0,20 / 0,45.
Opcje: `--dls-tracker`, `--detect-every`, `--gva-classify` (szybszy embedding na ramce z detektora,
model był uczony na ramkach powiększonych o 10%, więc alarm jest mniej stabilny) i `--zero-copy`
(klatki w pamięci VA, bez cech migania i ramki belki).

Klatki w RAM są w formacie BGRx, bo przy 3-kanałowym BGR `gvadetect` zamienia w samej klatce
kanały na RGB modelu (czerwony z niebieskim w wideo i w cechach migania). `gvapython` zapisuje
każdą klatkę od razu do JSON Lines, a CLI po zakończeniu `gst-launch-1.0` składa z nich
dokument `.json` w formacie backendu Python.

## Struktura repozytorium

| Ścieżka | Zawartość |
|---|---|
| [`ev_pipeline/`](ev_pipeline/) | silnik i CLI: detekcja, śledzenie, cechy migania, moduł decyzyjny, runtime OpenVINO |
| [`ev_pipeline/dlstreamer/`](ev_pipeline/dlstreamer/) | builder topologii GStreamera i moduł decyzyjny dla `gvapython` |
| [`src/evd/`](src/evd/) | aplikacja RESCUE LENS i generator raportów |
| [`training/`](training/) | etykietowanie, budowa zbiorów, trening, eksport i ewaluacja |
| [`dlstreamer/model_proc/`](dlstreamer/model_proc/) | deskryptor JSON studenta dla `gvaclassify` (YOLO czyta metadane z IR) |
| [`models/`](models/) | wagi OpenVINO IR |
| `labels/`, `reports/`, `output/` | etykiety, raporty ewaluacji, artefakty przebiegów |
