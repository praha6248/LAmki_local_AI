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

    TCN["<b>TCN</b> <code>temporal_tcn_lab</code><br/>okno 16 próbek, 15 Hz, start po 8<br/>wejście: embedding 128-D + 6 cech migania"]
    DEC["<b>Moduł decyzyjny</b> — histereza, okluzje<br/><code>EmbeddingTemporalDetector</code> / <code>TrackTemporalDecider</code>"]
    AND{"pojazd <b>AND</b> belka<br/>na tym samym śladzie"}

    OUT1["Podgląd i MP4<br/><code>annotate_frame</code>, <code>VideoSink</code>"]
    OUT2["Telemetria JSONL<br/><code>JsonMetadataWriter</code>, <code>gvametapublish</code>"]
    OUT3["Aplikacja RESCUE LENS<br/><code>src/evd/app.py</code> + raport"]

    SRC --> DET
    SRC --> GVD
    EMB --> TCN
    FLS --> TCN
    LMP -. "ramka belki po alarmie" .-> OUT1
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

## Co jest używane teraz, a co jest eksperymentem

Stan na 2 grudnia 2026. **Pogrubione nazwy** oznaczają rozwiązania nowatorskie
w tym projekcie.

**Domyślna ścieżka (CLI, aplikacja, DL Streamer):**

| Element | Co robi | Używane |
|---|---|---|
| YOLO11n INT8 + ByteTrack | wykrycie i śledzenie pojazdów | tak |
| **Student ResNet18-D + CBAM destylowany z DINOv2 na zepsutych cropach** | wygląd pojazdu z kiepskiej klatki drogowej; NPU | tak |
| **Nadzór uwagi CBAM maską błysku** | strata spójności uwagi kieruje sieć na dach w treningu | tak (w wagach studenta) |
| Cechy migania 6-D z adaptacyjnym progiem jasności (`flash_legacy.py`) | udział niebieskiego / czerwonego światła na dachu i grillu | tak |
| TCN `tcn_lab` na oknie 16 próbek | typ pojazdu i światła z historii śladu | tak |
| **Dwa niezależne alarmy (pojazd AND światła na tym samym śladzie)** | widać, którego warunku brakuje | tak |
| **Przekazanie śladu przy zmianie ID** (`handover_iou=0.3`) | gdy ByteTrack nada pojazdowi nowe ID, nowe ID przejmuje okno cech i stan alarmu zgubionego śladu w tym samym miejscu, więc alarm nie znika | tak (backend `python`) |
| Detektor lamp `lamp_int8` | rysuje ramkę belki dopiero po alarmie; **nie wpływa na decyzję** | tak, tylko wizualizacja |
| **Backend DL Streamer zero-copy ze wspólnym modułem decyzyjnym** | ta sama logika w C++ / GStreamer, klatki w pamięci iGPU | opcja `--backend dlstreamer` |

**Używane przy rozwoju i ocenie modeli:**

| Element | Co robi | Używane |
|---|---|---|
| **Cyfrowe bliźniaki z warstw lamp** (Blender: proceduralny i fotograficzny; Omniverse RTX) | ta sama klatka z kogutem włączonym i wyłączonym, różniąca się tylko pikselami lamp | tak: wykryły, że `tcn_lab` reaguje na wygląd, i służą jako test regresji |
| **Test regresji na bliźniakach** ([`training/twin_regression.py`](training/twin_regression.py)) | udział klatek z alarmem na bliźniaku bez sygnału i z sygnałem; błąd, gdy model alarmuje na wersji bez sygnału | tak, przy każdej zmianie modelu, przed realnym testem |
| Realne klipy ze zgaszonymi lampami (`evaluate_lights_off_extra.py`) | dodatkowy test fałszywych alarmów, 14 klipów | tak |
| Osobny tor oceny CARLA per pogoda (`evaluate_carla.py`) | wyniki syntetyczne zawsze osobno od realnych | tak |

Wynik testu bliźniaków (Blender `blender_v2` test + para Omniverse, 7 grup):

| Konfiguracja | Alarm bez sygnału | Alarm z sygnałem | Bliźniaki bez sygnału z alarmem |
|---|---|---|---|
| `tcn_lab` (domyślny) | 23 % klatek | 24 % klatek | 50 % |
| `tcn_lab` + bramka światła `tcn2d_v6band` ≥ 0,6 | 1 % | 12 % | 17 % |

`tcn_lab` alarmuje prawie tak samo bez sygnału i z sygnałem, czyli patrzy na
wygląd; bramka światła odcina alarmy bez sygnału.

**Czy model naprawdę wykrywa migające światło?** Częściowo. `tcn_lab` dostaje
cechy migania, ale bliźniaki z Blendera i Omniverse pokazały, że w praktyce
decyduje głównie wygląd pojazdu: na tej samej karetce alarmuje tak samo bez
sygnału, ze słabym i z mocnym błyskiem (73 % klatek), a na 12 z 14 realnych
klipów ze zgaszonymi lampami daje fałszywy alarm. Na skrzyżowaniach ze zwykłym
ruchem fałszywych alarmów nie ma (0/12), bo zwykłe auta nie wyglądają jak
pojazdy uprzywilejowane.

**Eksperymenty (kod na `main`, modele poza domyślną ścieżką):**

| Element | Wynik | Dlaczego nie domyślnie |
|---|---|---|
| **Siatka migotania bez progu** (`flicker.py`): 2×8 komórek dachu, bieżąca i poprzednia klatka, energia 1–5 Hz | reaguje na sam błysk: 0 % alarmów bez sygnału, 78 % przy mocnym | razem z `tcn2d` niższy recall na realnym teście |
| **Dwustrumieniowy `tcn2d`**: strumień światła widzi tylko zmiany w czasie, z pasmem DFT 1–5 Hz | jw. | recall 37–57 % zamiast 73 % |
| **Decyzja złożona z bramką światła** (`tcn_lab+tcn2d_X`, `min_light_prob`): typ z `tcn_lab`, błysk potwierdza model światła | z `tcn2d_v2band`: fałszywe alarmy na zgaszonych 7/14 zamiast 12/14; z `tcn2d_v6band` (trening z realnymi zgaszonymi): 4/7 zamiast 6/7 na odłożonych klipach | recall 50 % zamiast 73 % (z `tcn2d_v2band` i z `tcn2d_v6band`, bramka 0,6) |
| **Pary z realnych nagrań** (`paired_aug.py`): dorysowany / usunięty kogut na prawdziwych wozach | używane w treningu kandydatów | żaden kandydat nie przebił `tcn_lab` na realnym teście |
| **Bramka migotania bez uczenia** (`min_flicker`, `flicker_stat="intra"`): alarm wymaga zmiany koloru koguta między kolejnymi klatkami wideo w komórkach dachu | na danych strojenia zgaszone 1/7 zamiast 6/7 bez straty recall; na teście zgaszone 5/7 zamiast 6/7 (klatki z alarmem 13 % zamiast 52 %), bliźniaki bez sygnału 0 % | recall na teście 53 % zamiast 80 %: próg dobrany na walidacji nie przenosi się na część prawdziwych kogutów |
| `tcn_v6`: trening z realnymi klipami ze zgaszonymi lampami | fałszywe alarmy na odłożonych zgaszonych 4/7 zamiast 6/7 | recall 50 % zamiast 73 % |

**Jak ograniczyć fałszywe alarmy na zgaszonych lampach** (kolejność wg szans):

1. Więcej realnych klipów pojazdów uprzywilejowanych ze zgaszonymi lampami
   (dziś 14) i etykiety świateł na poziomie okna, nie całego klipu.
2. Bramka na sygnał migotania: alarm tylko przy energii 1–5 Hz na dachu
   (`min_light_prob` z modelem `tcn2d`). Działa, ale kosztem recall, dopóki
   strumień światła nie generalizuje lepiej.
3. Bliźniaki jako test regresji przy każdej zmianie modelu: alarm na wersji bez
   sygnału oznacza, że model patrzy na wygląd.

## Modele

| Plik w `models/` | Rola | Typowe urządzenie |
|---|---|---|
| `yolo11n_vehicle_ft_int8_openvino_model/yolo11n_vehicle_ft.xml` | detektor pojazdów (YOLO11n, INT8) | iGPU |
| `student_int8.xml` | embedder cropów (ResNet18-D + CBAM, destylowany student, INT8) | NPU |
| `temporal_tcn_lab.xml` | TCN na oknie 16 próbek | CPU / NPU |
| `lamp_int8_openvino_model/best.xml` | detektor lamp na ROI dachu | iGPU / CPU |

Ścieżki są rozwiązywane w [`ev_pipeline/variants.py`](ev_pipeline/variants.py).
ROI dachu podawane detektorowi lamp to górne 70 % ramki pojazdu powiększone
o 15 % (`EmbeddingTemporalDetector._lamp_box`).

## Embedder cropów — ResNet18-D + CBAM

Wygląd pojazdu opisuje mała sieć konwolucyjna, która zamienia crop śladu na
128-wymiarowy, L2-normalizowany wektor cech
([`ev_pipeline/models/student.py`](ev_pipeline/models/student.py)). Ten wektor —
razem z cechami migania — trafia do okna 16 próbek i dalej do TCN-a.

Dwie decyzje architektoniczne wynikają wprost z zadania:

* **ResNet18-D** zamiast zwykłego ResNet18 — wariant „D” zastępuje skrótowy
  splot 1×1 z krokiem 2 przez średnie pulowanie i splot 1×1, więc małe
  i oddalone belki świetlne nie wypadają przy zmniejszaniu rozdzielczości.
* **CBAM** (uwaga kanałowa i przestrzenna) po trzecim i czwartym bloku —
  kieruje sieć na dach pojazdu. Mapa uwagi przestrzennej z trzeciego bloku jest
  wyprowadzana na zewnątrz, by móc ją nadzorować w treningu.

Wejście to crop 160×160, a opcjonalna głowa wieloprototypowa (sub-center
cosine) obsługuje klasy niejednorodne wizualnie, np. oznakowaną i nieoznakowaną
policję.

### Destylacja z DINOv2

Student uczy się pod nadzorem zamrożonego nauczyciela
**DINOv2 ViT-B/14** (`vit_base_patch14_dinov2.lvd142m`), który nie bierze
udziału w inferencji — zostaje po nim tylko lekki `student_int8.xml`
([`training/train_student.py`](training/train_student.py)).

Sedno polega na asymetrii wejść: **nauczyciel widzi czysty crop 224×224,
student ten sam crop celowo zepsuty**. *Crop* to wycinek klatki z jednym
pojazdem (ramka śladu z detektora). „Zepsuty” znaczy, że przed podaniem
studentowi przechodzi losowe degradacje, które naśladują złe warunki na drodze
([`training/common.py`](training/common.py), `robust_augment`):

| Degradacja | Co naśladuje | Szansa |
|---|---|---|
| zmiana jasności i kontrastu (×0,6–1,4, ±30) | różne oświetlenie i ekspozycja kamery | 80 % |
| gamma 1,5–2,5 | noc: obraz ciemnieje, jasne lampy zostają jasne | 25 % |
| szum gaussowski | tani sensor, słabe światło | 30 % |
| smugi deszczu | deszcz na szybie lub w powietrzu | 15 % |
| rozmycie gaussowskie 3×3 / 5×5 | ruch, brak ostrości | 20 % |
| zmniejszenie i ponowne powiększenie (30–70 %) | odległy pojazd w niskiej rozdzielczości | 15 % |
| kompresja JPEG (jakość 20–80) | artefakty strumienia z kamery | 40 % |
| przesunięcie kadru do 12 % | niedokładna ramka detektora | 30 % |

Barwa nie jest nigdy zmieniana, bo kolor kogutów niesie informację o typie
pojazdu i stanie świateł. Nauczyciel DINOv2 dostaje ten sam crop bez degradacji.
Student musi dopasować swój embedding do embeddingu nauczyciela, więc uczy się
odtwarzać czysty opis pojazdu z kiepskiej klatki z drogi, a nie zapamiętywać
artefaktów konkretnego nagrania.

Funkcja straty składa się z czterech części:

| Składnik | Rola |
|---|---|
| entropia krzyżowa (wygładzanie etykiet, wagi klas) | klasyfikacja typu pojazdu |
| triplet (batch-hard, odległość kosinusowa) | rozsuwanie klas w przestrzeni embeddingów |
| destylacja (kosinusowa do tokenu CLS DINOv2) | przeniesienie wiedzy nauczyciela |
| spójność uwagi (mapa CBAM vs. maska błysku z OpenCV) | wskazanie, gdzie patrzeć |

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

Realny test (klipy nieużyte w treningu ani strojeniu), domyślna konfiguracja
`tcn_lab` (próg 0,45, `min_updates` 4, przekazanie śladu przy zmianie ID):

| Miara | Wynik |
|---|---|
| wykryte klipy z włączonymi światłami | 80 % (24/30) |
| fałszywe alarmy na skrzyżowaniach | 0/12 (jedno zdarzenie krótsze niż 3 klatki) |
| fałszywe alarmy na pojazdach ze zgaszonymi lampami (test) | 1/2 |
| fałszywe alarmy na 7 odłożonych realnych klipach ze zgaszonymi lampami | 6/7 |
| mediana czasu do alarmu | 1,5 s |
| ramka w miejscu pojazdu (IoU ≥ 0,3, klatki z adnotacją) | 40 % |

Wyniki kandydatów w nocnych raportach porównywano z `tcn_lab` przy
`min_updates` 6 i bez przekazania śladu (recall 73 %).

## Zbiór danych

Całe grupy z jednego źródła mają wspólny podział, również między krótkim
i długim zestawem wideo, więc walidacja na długich klipach nie przecieka
materiałem treningowym. Etykiety pojazdu i lampy łączy ścieżka `mp4` oraz
lokalny znacznik PTS `timestamp_s`; ramki `xyxy_norm` używają kolejności
`[x_min, y_min, x_max, y_max]` znormalizowanej do 0–1. W rozszerzonych plikach
JSONL `quality=tracking_fb` oznacza ramki propagowane przez śledzenie od
pozycji oznaczonej ręcznie, a nie narysowane ręcznie.

## Po co dane syntetyczne i bliźniaki

Główny problem modelu: alarm ma zależeć od **migającego koguta**, a nie od samego
wyglądu pojazdu uprzywilejowanego. Realne nagrania prawie nie zawierają karetek
i wozów ze zgaszonymi lampami, więc model łatwo uczy się skrótu „wygląda jak
karetka = alarm”. Każde źródło poniżej odpowiada na inne pytanie:

| Źródło | Do czego służy | Czego nie daje |
|---|---|---|
| **CARLA** (`carla_500`) | dużo scen z ruchem, pogodą, nocą i deszczem, z etykietami świateł na klatkę; dodatkowe okna treningowe i osobny tor testu per pogoda | realistycznego wyglądu; dokładnych par: każde odtworzenie sceny różni się fizyką i ruchem, więc nie da się pokazać tej samej klatki z kogutem i bez |
| **Blender, tryb proceduralny** (`blender_v2`) | **dokładne bliźniaki**: scena renderowana warstwami (tło + każda grupa lamp osobno), więc ta sama klatka istnieje z kogutem włączonym i wyłączonym; dowolny wzór błysku, PWM LED, czas naświetlania, rolling shutter; tani test, czy model patrzy na kogut | realizmu: proste bryły, więc słabo nadaje się do nauki wyglądu i detekcji |
| **Blender, tryb fotograficzny** (`blender_photo_v1`) | te same dokładne bliźniaki, ale z prawdziwym tłem i oświetleniem z panoramy HDR oraz teksturowanym modelem karetki | różnorodności: jedna panorama, jeden model, nieruchoma kamera |
| **Omniverse RTX** (pilot `omniverse_foto`) | fotorealistyczny render z ray tracingiem i maskami; para bez sygnału / słaby / mocny błysk jako test regresji | gotowego zbioru do treningu (kierunek dalszy, opis niżej) |
| **Pary z realnych nagrań** (`training/paired_aug.py`) | realne wozy z dorysowanym lub usuniętym kogutem: bliźniaki w domenie prawdziwych kamer | idealnej zgodności: dorysowany kogut jest przybliżeniem |
| **Realne klipy ze zgaszonymi lampami** (`dataset_pobrane/lights_off`) | prawdziwe negatywy, których brakuje w zbiorze; połowa idzie do treningu, połowa zostaje tylko do testu | dużej liczby: 14 zweryfikowanych klipów |

Co z tego wynikło (noc 1–2 grudnia 2026, szczegóły w `reports/overnight_20261202*.md`):

* Bliźniaki z Blendera i Omniverse **pokazały skrót wyglądowy wprost**: domyślny
  `tcn_lab` alarmuje w 73 % klatek zarówno na karetce bez sygnału, jak i ze
  słabym oraz mocnym błyskiem; na 14 realnych klipach ze zgaszonymi lampami
  alarmuje na 12.
* Modele z osobnym strumieniem światła (`tcn2d`) reagują na kogut (np. 0 % bez
  sygnału i 78 % przy mocnym błysku), ale na realnym teście wykrywają mniej
  (37–57 % zamiast 73 %). Dane syntetyczne nie usunęły tego spadku, dlatego
  domyślny model pozostaje bez zmian.
* Najważniejszą rolą danych syntetycznych jest więc **test regresji**: każda
  zmiana modelu jest sprawdzana na tych samych bliźniakach, zanim trafi na realny
  test. Do treningu najbardziej obiecujące są dane realne (pary z realnych
  nagrań i realne negatywy).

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

![Przykładowe klatki z CARLA: wóz strażacki, karetki i radiowóz w różnych warunkach pogodowych](assets/synthetic/carla_examples.jpg)

### Zbliżenia z Blendera (cyfrowe bliźniaki)

[`sim/blender/`](sim/blender/README.md) renderuje proceduralne pojazdy z emisyjnymi
modułami lamp, różnymi wzorami błysku i opcjonalną symulacją rolling shutter
(`../dataset_syntetyczny/blender_v1/`, format jak CARLA). Każda scena ma
**bliźniaka identycznego co do piksela poza lampami** (światła włączone /
wyłączone; od `blender_v2`, w `blender_v1` wersja bez świateł miała inną jasność
całej klatki), więc model, który alarmuje na obu, reaguje na wygląd pojazdu, a nie
na błysk. Zbiór można dołożyć do treningu jako kolejne źródło syntetyczne:
`build_sequences assemble --synthetic-extra ROOT:TRACKS:FEATURES[:WEIGHT]`.

![Bliźniaki z Blendera: ta sama klatka ze światłami włączonymi (lewa połowa) i wyłączonymi (prawa połowa); po prawej stronie każdej połowy powiększenie obszaru w żółtej ramce](assets/synthetic/blender_twins.jpg)

Każdy wiersz to ta sama klatka tego samego klipu: lewa połowa ze światłami
włączonymi, prawa z wyłączonymi; żółta ramka pokazuje powiększony obszar lamp.
Geometria jest uproszczona (proceduralne bryły), więc zbiór służy głównie do
kontrolowanych porównań sygnału błysku, a nie do nauki wyglądu pojazdu.

#### Tryb fotograficzny Blendera

Ten sam mechanizm warstw z realistycznym wyglądem: panorama HDR (Poly Haven,
*German Town Street*, CC0) daje oświetlenie i tło, płaszczyzna jezdni
odtwarza zdjęcie z cieniem pojazdu i poświatą kogutów, a pojazd to teksturowany
model Mercedes Sprinter 413 (model Spaehling, opublikowany przez GRIP420 na
Sketchfab, CC BY 4.0). Lampy są nałożone na koguty modelu i renderowane jako
osobne warstwy, więc bliźniaki włączone / wyłączone nadal różnią się tylko
światłem (`render_passes.py --hdri ... --gltf ...`, opis w
[`sim/blender/README.md`](sim/blender/README.md)). Kamera jest nieruchoma
(środek panoramy).

![Tryb fotograficzny Blendera: ta sama klatka ze światłami włączonymi i wyłączonymi, z powiększeniem koguta w żółtej ramce](assets/synthetic/blender_photo_twins.jpg)

### Omniverse / OpenUSD

[`sim/omniverse/replicator_beacons.py`](sim/omniverse/replicator_beacons.py)
eksportuje pojazdy z Blendera do USD i renderuje klipy w Replicatorze (Isaac Sim)
w tym samym formacie adnotacji co CARLA. Trwa pilot z teksturowanym modelem karetki
i fotograficznym tłem z panoramy HDR; przykładowe klatki zostaną dodane, gdy
różnica między światłami włączonymi i wyłączonymi będzie na nich wyraźnie widoczna.

**Kierunek dalszych prac (przy większej ilości czasu):** trening na klipach z
Omniverse RTX z teksturowanymi modelami pojazdów i fotograficznym tłem. Wymaga to
najpierw: wyraźniejszego błysku lamp (dziś różnica włączone / wyłączone jest
słabo widoczna), poprawnych ramek lamp z segmentacji soczewek, ruchomej kamery
zamiast nieruchomej panoramy i większej liczby modeli pojazdów (licencje CC BY).
Taki zbiór łączyłby realizm wyglądu z dokładnymi bliźniakami światła, czego nie
daje ani CARLA, ani uproszczony Blender.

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

Aplikacja okienkowa analizuje nagrania przez DL Streamer, gdy jest dostępny. W kontenerze `evd` wtyczki
DL Streamer są w obrazie; uruchomiona natywnie korzysta z kontenera `dlstreamer` (wymaga Dockera).
Bez wtyczek DL Streamer i bez Dockera używa silnika Python/OpenVINO
w tym samym procesie (CPU/GPU/NPU); w raporcie widać to jako `backend: python`.
Nagranie wybiera się w oknie aplikacji (przeciągnięcie pliku albo okno wyboru). Na Linuksie nakładka
`docker-compose.gui-linux.yml` montuje katalog domowy oraz `/media` i `/mnt` pod tymi samymi ścieżkami
(tylko do odczytu), więc można otworzyć dowolne nagranie z komputera, np. `~/Pobrane/film.mp4`.
Widoczne są też `data/` i `test_videos/` repozytorium oraz zbiór `../dataset_ujednolicony` (`/app/dataset`).

Na Windows aplikację uruchamiają `scripts/run_app.bat` i
`scripts/run_app_docker.bat`; wariant Docker wymaga Docker Desktop z WSLg.

### Ikona na pulpicie (Linux)

```bash
bash scripts/install_desktop_icon.sh
```

Dodaje ikonę „aLArmki” na pulpicie i w menu aplikacji; kliknięcie uruchamia
[`scripts/run_app.sh`](scripts/run_app.sh), czyli aplikację z bieżącego kodu repozytorium
(po `git pull` następne uruchomienie to już nowa wersja). Komunikaty trafiają do `output/app.log`.
Skrypt instalacyjny trzeba uruchomić ponownie tylko po przeniesieniu folderu repozytorium.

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
