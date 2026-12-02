# aLArmki

aLArmki analizuje nagrania drogowe i wykrywa **pojazdy uprzywilejowane na
sygnale**. Wykrycie jest prawdziwe dopiero wtedy, gdy spełnione są **oba**
warunki naraz: rozpoznano *pojazd* uprzywilejowany **oraz** wykryto na nim *włą
czoną belkę świetlną*. 

Zdarzenie zachodzi dopiero wtedy, gdy spełnione są **dwa warunki naraz**:

1. widać **pojazd uprzywilejowany**,
2. na tym samym pojeździe **migają światła ostrzegawcze**.

## Uruchamianie

**Ikoną.** Aplikację uruchamia się dwuklikiem ikony aLArmki, jak każdy
inny program. Po starcie wystarczy przeciągnąć nagranie do okna albo wybrać
je z dysku.

**Z terminala.** Instalacja zależności i start aplikacji:

```bash
uv sync --extra cpu
python -m src.evd.app
```

Ta sama analiza bez okna, z zapisem wyników do `output/`:

```bash
python -m ev_pipeline data/film.mp4 --backend dlstreamer --no-display
```

Bez instalowania DL Streamera na komputerze aplikację można uruchomić w
Dockerze, gdzie DL Streamer i sterowniki Intela są już w obrazie:

```bash
export RENDER_GID=$(stat -c %g /dev/dri/renderD128)
xhost +local:docker
docker compose -f docker-compose.evd.yml -f docker-compose.linux.yml -f docker-compose.gui-linux.yml run --rm evd
```

## Pipeline Intel DL Streamer

Nagrania są analizowane przez **Intel DL Streamer**, czyli zestaw gotowych
elementów do analizy wideo zbudowany na GStreamerze. Obraz płynie przez łańcuch
elementów jak przez taśmę produkcyjną: każdy element wykonuje jeden krok i
przekazuje klatkę dalej razem z dopisanymi informacjami (ramkami pojazdów,
ich numerami, ocenami). Ciężką pracę wykonują elementy, które korzystają
bezpośrednio z karty graficznej zintegrowanej z procesorem (iGPU) i z układu
NPU przeznaczonego do sieci neuronowych.

```mermaid
flowchart TD
    S["<b>1. Źródło</b><br/>plik MP4 albo strumień RTSP"]
    DEC["<b>2. Dekodowanie</b><br/>sprzętowe, na iGPU"]
    DET["<b>3. Wykrycie pojazdów</b> — gvadetect<br/>YOLO11n na iGPU"]
    TRK["<b>4. Śledzenie</b> — gvatrack<br/>stały numer każdego pojazdu"]
    DCZ["<b>5. Decyzja</b> — gvapython<br/>opis wyglądu: uczeń ResNet18-D + CBAM na NPU<br/>pomiar migania<br/>model czasowy: TCN na CPU<br/>alarmy"]
    MQ["<b>MQTT</b> (opcjonalnie)<br/>alerty do innych systemów"]
    WM["<b>6. Rysowanie</b> — gvawatermark<br/>ramki tylko przy alarmie"]
    ENC["<b>7. Zapis</b><br/>kodowanie H.264 na iGPU, plik MP4"]
    JS["Wyniki klatka po klatce<br/>(JSON)"]
    APP["Aplikacja: podgląd na żywo,<br/>oś czasu, raport"]

    S --> DEC --> DET --> TRK --> DCZ --> WM --> ENC
    DCZ -.-> MQ
    DCZ --> JS --> APP
```

1. **Źródło.** Plik wideo z dysku albo obraz z kamery sieciowej (RTSP).
2. **Dekodowanie.** Rozpakowanie skompresowanego wideo do pojedynczych klatek
   wykonuje sprzętowy dekoder w iGPU, więc procesor zostaje wolny dla dalszej
   pracy.
3. **Wykrycie pojazdów (`gvadetect`).** Sieć neuronowa YOLO11n, dotrenowana na
   nagraniach drogowych, znajduje na każdej klatce wszystkie pojazdy i otacza
   je ramkami. Działa na iGPU. Odrzuca niepewne wykrycia, np. witryny sklepów
   pomylone z autami.
4. **Śledzenie (`gvatrack`).** Łączy ramki z kolejnych klatek, tak że każdy
   pojazd dostaje stały numer. Dzięki temu system wie, że to ten sam samochód
   w kolejnych klatkach, także gdy na chwilę zasłoni go inne auto.
5. **Decyzja (`gvapython`).** Tu działa właściwa logika aLArmki. Dla każdego
   śledzonego pojazdu:
   * na każdej klatce sprawdza, czy obszar nad dachem migocze w tempie
     typowym dla kogutów (od 1 do 5 błysków na sekundę);
   * około 15 razy na sekundę wycina fragment obrazu z pojazdem i zamienia go
     na zwięzły opis wyglądu (mała sieć neuronowa uruchamiana na NPU), a także
     mierzy, ile jest na nim niebieskiego i czerwonego światła;
   * przekazuje historię ostatnich pomiarów, około jednej sekundy, do modelu
     czasowego, który odpowiada na dwa pytania: *czy to pojazd służb?* i *czy
     ma włączone światła ostrzegawcze?* Miganie jest zjawiskiem w czasie,
     a na pojedynczej klatce kogut może być akurat zgaszony, dlatego decyzja
     opiera się na historii, a nie na jednym zdjęciu;
   * włącza lub wyłącza dwa osobne alarmy: *pojazd uprzywilejowany* i
     *światła włączone*. Alarm włącza się, gdy ocena jest pewna, i gaśnie
     dopiero po kilkunastu kolejnych pomiarach poniżej progu, więc nie miga
     razem z kogutem i nie znika, gdy pojazd na moment zniknie z widoku.
     Alarm świateł wymaga dodatkowo, by nad dachem było widać rzeczywiste
     migotanie (**bramka migotania**), co ogranicza fałszywe alarmy na
     pojazdach służb ze zgaszonymi lampami;
   * pojazdowi spełniającemu oba warunki dopisuje ramkę z nazwą służby
     i ramkę belki świetlnej, a stan każdej klatki zapisuje do pliku wyników.
6. **Rysowanie (`gvawatermark`).** Nanosi na obraz tylko pojazdy z alarmem,
   a nie wszystkie wykryte auta.
7. **Zapis.** Klatki z naniesionymi ramkami koduje sprzętowy koder H.264
   w iGPU i zapisuje do pliku MP4. Zamiast pliku można wybrać okno podglądu.

Opcjonalnie wyniki każdej klatki mogą być na bieżąco wysyłane do brokera
**MQTT**, np. do sterownika sygnalizacji świetlnej albo systemu
dyspozytorskiego.

**Podział pracy między układy.** Dekodowanie, wykrywanie pojazdów i kodowanie
wyniku wykonuje iGPU, opis wyglądu pojazdów NPU, a pomiar migania, model
czasowy i decyzję procesor. Na komputerze bez NPU lub iGPU modele same
przechodzą na następny dostępny układ, aż do zwykłego procesora.

**Aplikacja.** Aplikacja okienkowa uruchamia pipeline jako osobny proces:
lokalnie, jeśli DL Streamer jest zainstalowany, a w przeciwnym razie w
kontenerze Docker. Odczytuje wyniki w miarę ich powstawania i odtwarza
nagranie w jego naturalnym tempie, więc analiza wygląda jak podgląd na żywo.
Po zakończeniu powstaje raport z osią czasu i listą wykrytych pojazdów.

## Co jest używane

| Model | Zadanie | Układ |
|---|---|---|
| YOLO11n, dotrenowany, INT8 | wykrywanie pojazdów na klatce | iGPU |
| Uczeń ResNet18-D + CBAM, INT8 | zwięzły opis wyglądu pojazdu | NPU |
| TCN (sieć czasowa) | typ pojazdu i stan świateł z ostatniej sekundy | CPU |
| YOLO11n detektor lamp, INT8 | zaznaczenie belki świetlnej na obrazie (nie wpływa na decyzję) | iGPU |

| Technologia | Do czego |
|---|---|
| Intel DL Streamer (GStreamer) | pipeline analizy wideo |
| Intel Distribution of OpenVINO | uruchamianie wszystkich modeli na iGPU, NPU i CPU |
| PyTorch, Ultralytics | trening modeli |
| DINOv2 | nauczyciel dla modelu ucznia |
| CARLA, Blender, NVIDIA Omniverse | dane syntetyczne i cyfrowe bliźniaki |
| PySide6 (Qt) | aplikacja okienkowa |
| Docker | powtarzalne uruchomienie z DL Streamerem i sterownikami |
| MQTT | wysyłanie alertów do innych systemów |

**Jak to zostało zrealizowane:**

* **Nauczyciel DINOv2 i uczeń.** DINOv2 to duża sieć, która bardzo dobrze
  opisuje obrazy, ale jest za ciężka do pracy na żywo. Posłużyła jako
  nauczyciel: widzi czysty wycinek z pojazdem, a mała sieć ucząca się (uczeń)
  dostaje ten sam wycinek celowo zepsuty: przyciemniony, zaszumiony, z
  deszczem, rozmyty albo mocno skompresowany. Uczeń ma dać taki sam opis jak
  nauczyciel, więc uczy się rozpoznawać pojazd także w złych warunkach. Do
  działania trafia tylko lekki uczeń.
* **Uwaga skierowana na dach (CBAM).** Uczeń ma wbudowany mechanizm uwagi,
  który w czasie treningu jest nakierowywany na miejsca, gdzie błyskają lampy.
  Sieć uczy się więc patrzeć na dach, a nie na tło.
* **Sieć czasowa (TCN).** Ocenia ciąg pomiarów z ostatniej sekundy, a nie
  pojedyncze zdjęcie, bo miganie widać dopiero w czasie.
* **Kwantyzacja INT8.** Modele są zapisane w formacie OpenVINO z liczbami
  8-bitowymi, co przyspiesza je na iGPU i NPU i zmniejsza ich rozmiar przy
  niewielkiej utracie dokładności.

## Dotrenowanie detektorów YOLO

Detektory nie uczyły się od zera. Startowały z gotowego modelu YOLO11n, który
już rozpoznaje samochody na zwykłych zdjęciach, i zostały douczone na
materiale z tego zadania: nagraniach drogowych, także nocnych i w deszczu.
Detektor pojazdów douczono na publicznych zbiorach zdjęć z dróg i na klatkach
z własnych nagrań, a detektor lamp na ręcznie zaznaczonych kogutach, zbiorze
z Roboflow i klipach z symulatora CARLA. Gotowe modele sprawdzono na
odłożonych nagraniach i zapisano w formacie OpenVINO.

## Zbiór danych

* **Nagrania prawdziwe:** klipy z pojazdami służb na sygnale i bez sygnału oraz
  zwykły ruch na skrzyżowaniach. Ręcznie oznaczono, gdzie jest pojazd, jakiej
  jest służby i czy ma włączone światła.
* **Zbiory publiczne** (EVdet, BDD100K, Roboflow): dodatkowe zdjęcia pojazdów
  i lamp do douczenia detektorów.
* **Dane syntetyczne** z CARLA, Blendera i Omniverse (opis niżej).
* **Uczciwy podział.** Klipy z jednego źródła trafiają w całości albo do
  nauki, albo do testu, więc test sprawdza materiał, którego model nie widział.
  Wyniki na danych syntetycznych są zawsze raportowane osobno od wyników na
  danych prawdziwych.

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

## Wymagania i ich spełnienie

| Wymaganie | Spełnienie |
|---|---|
| **Performance against KPIs** | Na odłożonych prawdziwych nagraniach: wykryto 22 z 30 pojazdów na sygnale (73 %), 0 fałszywych alarmów na 12 nagraniach zwykłych skrzyżowań, typowy czas do alarmu 1,5 s. Działanie na żywo: ok. 45 klatek/s całego systemu na laptopie z Intel Core Ultra 7 165U przy ok. 7 % obciążenia CPU; pipeline DL Streamer przetwarza nagranie 1080p z prędkością 60 klatek/s. |
| **Innovation & creativity** | Uczeń destylowany z DINOv2 na celowo zepsutych obrazach; uwaga sieci nakierowana na koguty; dwa niezależne alarmy (pojazd i światła); bramka migotania; cyfrowe bliźniaki (ta sama klatka z kogutem włączonym i wyłączonym) jako test, czy model reaguje na światło, a nie na wygląd. |
| **Quality (stability, reliability)** | Alarm z histerezą: nie miga razem z kogutem i nie znika, gdy pojazd na chwilę zniknie z widoku. Gdy brakuje NPU lub iGPU, modele same przechodzą na inny układ. Testy automatyczne sprawdzają, że oba silniki podejmują te same decyzje. Każda zmiana modelu jest sprawdzana na bliźniakach i na odłożonych nagraniach. Uruchomienie w Dockerze jest powtarzalne. |
| **Stretch goal** | Praca na trzech układach naraz (iGPU, NPU, CPU), obsługa kamer RTSP, wysyłanie alertów przez MQTT. Eksperymentalnie: tryb zero-copy bez kopiowania klatek z pamięci iGPU, pipeline dla wielu kamer naraz i tryb bezpieczny dla sterownika sygnalizacji (prośba o potwierdzenie przy niepewnej decyzji). |
| **Framework: Intel DL Streamer** | Cała analiza w aplikacji biegnie przez pipeline DL Streamera: `gvadetect`, `gvatrack`, `gvapython`, `gvawatermark`, `gvametapublish`, `gvafpscounter`, z dekodowaniem i kodowaniem wideo na iGPU. |
| **Inference engine: Intel Distribution of OpenVINO** | Wszystkie modele działają przez OpenVINO (wersja 2026.5) w formacie IR z kwantyzacją INT8, rozłożone na iGPU, NPU i CPU, z pamięcią podręczną skompilowanych modeli dla szybkiego startu. |