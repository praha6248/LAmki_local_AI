# Sieci w backendzie DL Streamer: co robią, jak działają i jak zostały wytrenowane

Dokument opisuje każdą sieć neuronową, która pracuje w backendzie
`--backend dlstreamer`, razem z krokami bez sieci, które dostarczają jej dane.
Stan na 2 grudnia 2026.

## Zasada ogólna

DL Streamer **tylko uruchamia** gotowe modele. Wszystkie sieci są trenowane
osobno, w PyTorch / Ultralytics na karcie NVIDIA, skryptami z
[`training/`](../training/). Na końcu każdy model jest eksportowany do formatu
**OpenVINO IR** (`.xml` + `.bin`) w [`models/`](../models/). Te same pliki
czytają oba backendy: `python` i `dlstreamer`.

| Plik w `models/` | Sieć | Element DL Streamera | Urządzenie |
|---|---|---|---|
| `yolo11n_vehicle_ft_int8_openvino_model/yolo11n_vehicle_ft.xml` | detektor pojazdów YOLO11n, INT8 | `gvadetect` | iGPU |
| `student_int8.xml` | student ResNet18-D + CBAM, INT8 | `gvaclassify` (zapas: `gvapython`) | NPU / iGPU |
| `temporal_tcn_lab.xml` | sieć czasowa TCN, FP32 | `gvapython` → OpenVINO | CPU |
| `lamp_int8_openvino_model/best.xml` | detektor lamp YOLO11n | **nieużywany** w DL Streamerze | — |

## Przepływ jednej klatki

```
plik / RTSP → decodebin3 → gvadetect (YOLO) → gvatrack → gvaclassify (student)
           → gvapython (cechy migania + TCN + decyzja) → gvawatermark → MP4 / JSON / MQTT
```

Po taśmie GStreamera płynie bufor z klatką, a każdy element dokleja do niego
metadane: ramki pojazdów (`RegionOfInterest`), ID śladu i tensory. Z
`--zero-copy` klatka przez cały czas zostaje w pamięci iGPU (VA-API).
Elementy `queue` rozdzielają etapy na wątki, więc iGPU i NPU pracują równolegle.

Dla wideo 30 kl./s cięższa praca dzieje się co drugą klatkę: embedding, cechy
migania i ocena TCN. Daje to 15 próbek na sekundę na każdy ślad.

---

## 1. Detektor pojazdów: YOLO11n

### Rola

Znajduje każdy pojazd na klatce. Ma jedną klasę, `vehicle`. Nie rozróżnia
karetki od auta osobowego, bo to robią dalsze sieci.

### Jak działa

* Klatka jest skalowana z letterboxem do wejścia sieci.
* **Backbone** splotowy (bloki C3k2) wyciąga cechy w trzech skalach: 1/8, 1/16
  i 1/32 rozdzielczości.
* **Szyja** FPN/PAN miesza skale, żeby małe i duże pojazdy miały dobre cechy.
* **Głowa bez kotwic** dla każdego punktu siatki przewiduje pewność obiektu
  i odległości do czterech krawędzi ramki.
* **NMS** usuwa zdublowane ramki.

W DL Streamerze `gvadetect` czyta typ modelu, etykiety i letterbox z metadanych
Ultralytics zapisanych w IR i robi dekodowanie oraz NMS w C++. Próg pewności
wynosi 0,30 (`DLS_DET_CONF`), wyżej niż 0,2 w Pythonie, żeby odrzucać np. witryny
sklepów.

### Dlaczego ta sieć

* Wersja nano ma około 2,6 mln parametrów i po INT8 działa w czasie rzeczywistym
  na zintegrowanej grafice Intela, a detektor musi przetworzyć każdą klatkę.
* DL Streamer ma gotowy parser YOLO, więc ta sama waga działa w obu backendach.

### Trening ([`training/build_det_dataset.py`](../training/build_det_dataset.py), Ultralytics)

* **Start:** gotowe wagi YOLO11n wytrenowane na **COCO** (Microsoft, około 118 tys.
  zdjęć, 80 klas, w tym samochód, autobus, ciężarówka i motocykl).
* **Dane douczenia**, wszystkie klasy pojazdów sprowadzone do jednej klasy `vehicle`:
  * **EVdet**: około 14 tys. klatek, głównie z kamer samochodowych z radiowozami
    i karetkami; 9 klas (policja, karetka, auto, motocykl, straż, autobus,
    pojazd ratowniczy, ciężarówka, wojsko); licencja MIT;
  * **BDD100K** (Berkeley DeepDrive): około 2,3 tys. klatek zwykłego ruchu
    w dzień, w nocy i w deszczu;
  * **oznaczone klatki z naszych nagrań.**
* Walidacja na wydzielonych podziałach, potem eksport do OpenVINO INT8
  ([`training/export_openvino.py`](../training/export_openvino.py)).

---

## 2. Śledzenie: `gvatrack` (bez sieci)

`gvatrack tracking-type=short-term-imageless` łączy ramki z kolejnych klatek
w ślady tylko na podstawie położenia i rozmiaru, bez pikseli, i nadaje
`object_id`. Jeśli ID brakuje, `gvapython` dopasowuje ramkę do poprzedniej klatki
po nakładaniu (IoU ≥ 0,3).

W odróżnieniu od backendu Python (ByteTrack) **nie ma tu przekazania śladu przy
zmianie ID** (`handover_iou`). Gdy tracker zgubi pojazd, jego okno zaczyna się
od zera.

---

## 3. Student: ResNet18-D + CBAM

### Rola

Zamienia wycinek pojazdu (crop) na **wektor 128 liczb** opisujący jego wygląd:
typ pojazdu, oznakowanie, kształt i lampy na dachu.

### Jak działa w DL Streamerze

* `gvaclassify inference-region=roi-list` co drugą klatkę wycina każdy region,
  skaluje go z zachowaniem proporcji (wypełnienie 114) do 160×160 i normalizuje
  średnią i odchyleniem z ImageNet
  ([`dlstreamer/model_proc/student_embed.json`](../dlstreamer/model_proc/student_embed.json)).
* Liczy w paczkach po 8 na NPU. Dla CPU i GPU tworzona jest automatycznie kopia
  z dynamicznym rozmiarem paczki.
* Wynik jest doklejany do regionu jako tensor `student_embedding`.
* `gvaclassify` wycina ramkę z detektora bez zmian, a `gvapython` i backend
  Python powiększają ją o 10 %, tak jak cropy w treningu. Gdy `gvaclassify` nie
  da wektora, `gvapython` liczy go sam z powiększonego cropa.

### Architektura ([`ev_pipeline/models/student.py`](../ev_pipeline/models/student.py))

* **ResNet18-D:** 4 etapy bloków resztkowych, 64 → 128 → 256 → 512 kanałów,
  około 11 mln parametrów. Wariant „D” przy zmniejszaniu rozdzielczości używa
  średniego pulowania przed splotem 1×1, zamiast splotu z krokiem 2, który
  wyrzuca 3/4 pikseli. Mała, odległa belka świetlna nie znika więc przy
  zmniejszaniu obrazu.
* **CBAM** po 3. i 4. etapie:
  * uwaga kanałowa decyduje, które cechy są ważne (np. kolor niebieski);
  * uwaga przestrzenna decyduje, gdzie patrzeć (np. dach).
* **Szyja:** średnie pulowanie, warstwy 512 → 512 → 128 i normalizacja L2.
* W treningu działają też głowa klas, projekcja do przestrzeni nauczyciela
  i mapa uwagi. W eksporcie zostaje tylko wektor 128-D.

### Dlaczego ta sieć

* Dobrze kwantyzuje się do INT8 i jest wspierana przez NPU Intela.
* Wektor niesie więcej informacji niż sama klasa, a ostateczną decyzję podejmuje
  sieć czasowa na 16 takich wektorach.
* Wiedzę dużego modelu przenosi destylacja (opis niżej).

### Trening ([`training/prepare_crops.py`](../training/prepare_crops.py), [`training/train_student.py`](../training/train_student.py))

**Start:** ResNet18-D wytrenowany na ImageNet (`timm`). CBAM i głowy są
inicjowane od nowa.

**Dane, czyli cropy pojazdów** z kontekstem wokół ramki:

* EVdet z klasami: policja, straż, karetka, inne służby, cywilny;
* BDD100K: wszystkie auta jako cywilne;
* ramki z naszych nagrań;
* cywilne są losowo przerzedzane, bo jest ich znacznie więcej.

**Nauczyciel:** zamrożony **DINOv2 ViT-B/14** (`vit_base_patch14_dinov2.lvd142m`,
około 86 mln parametrów, uczony samonadzorowanie na 142 mln obrazów). Działa
tylko w treningu.

**Asymetria wejść:** nauczyciel widzi **czysty** crop 224×224, a student ten
sam crop 160×160 **zepsuty** losowymi degradacjami
([`training/common.py`](../training/common.py), `robust_augment`):

| Degradacja | Co naśladuje | Szansa |
|---|---|---|
| jasność i kontrast ×0,6–1,4, ±30 | różne oświetlenie i ekspozycja | 80 % |
| gamma 1,5–2,5 | noc; jasne lampy zostają jasne | 25 % |
| szum gaussowski | tani sensor, słabe światło | 30 % |
| smugi deszczu | deszcz | 15 % |
| rozmycie 3×3 / 5×5 | ruch, brak ostrości | 20 % |
| zmniejszenie i powiększenie (30–70 %) | odległy pojazd | 15 % |
| kompresja JPEG (jakość 20–80) | strumień z kamery | 40 % |
| przesunięcie kadru do 12 % | niedokładna ramka detektora | 30 % |

Barwa nie jest nigdy zmieniana, bo kolor koguta niesie informację.

**Strata** składa się z czterech części:

1. entropia krzyżowa typu pojazdu, z wygładzaniem etykiet i wagami klas;
   głowa kosinusowa z 3 prototypami na klasę obsługuje klasy niejednorodne,
   np. policję oznakowaną i nieoznakowaną;
2. triplet (batch-hard, odległość kosinusowa): wektory tej samej klasy blisko,
   różnych daleko;
3. destylacja: podobieństwo kosinusowe do tokenu CLS DINOv2;
4. spójność uwagi (waga 0,2): mapa uwagi CBAM z 3. etapu ma pokrywać maskę
   błysku wyliczoną w OpenCV, czyli sieć ma patrzeć na koguty.

**Przebieg:** 30 epok, paczki po 192. W ostatnich 3 epokach do wejścia dodawane
są ataki FGSM (ε = 2/255), czyli minimalne zaburzenia dobrane tak, żeby
najbardziej zmyliły sieć. Na końcu eksport do INT8 o stałym kształcie
`[8, 3, 160, 160]`.

---

## 4. Cechy migania (OpenCV, bez sieci)

Liczone w `gvapython` z pikseli, **tylko bez `--zero-copy`**:

* **6 cech migania** (`flash_legacy.py`): udział i jasność niebieskiego,
  czerwonego i pomarańczowego światła na pasie dachu i grilla w HSV. Próg
  jasności zależy od średniej jasności obszaru, więc działa w dzień, w nocy
  i w tunelu. Te cechy są wejściem TCN.
* **Siatka migotania dachu** (`flicker.py`): górne 60 % ramki podzielone na 2×8
  komórek, w każdej średnia jasność oraz kolor niebieski i czerwony; liczona na
  każdej klatce. Energia zmian w paśmie 1–5 Hz zasila **bramkę migotania**
  (`DLS_FLICKER_GATE = 0.03`) i ramkę belki na podglądzie.

Z `--zero-copy` piksele nie trafiają do procesora, więc 6 cech migania to zera,
a siatka się nie liczy.

---

## 5. Sieć czasowa: TCN `tcn_lab`

### Rola

Na podstawie historii śladu, około 1 s, ocenia dwie rzeczy:

* `p_emergency`: czy to pojazd uprzywilejowany;
* `p_light`: czy ma włączone światła sygnałowe.

### Wejście

Okno do 16 próbek, każda złożona z 128 liczb ze studenta, 6 cech migania i maski
(prawdziwa próbka czy luka). Ocena zaczyna się po 8 próbkach (pół okna).

### Architektura ([`ev_pipeline/models/temporal.py`](../ev_pipeline/models/temporal.py), `TemporalTCN`, około 293 tys. parametrów)

1. Normalizacja cech statystykami treningu; brakujące próbki są zerowane.
2. Splot 1×1 do 128 kanałów; maska jest dodatkowym kanałem.
3. **Gałąź różnic:** splot o szerokości 2 patrzy na kolejne pary próbek, czyli
   na zmianę w czasie (miganie to zmiana).
4. **3 bloki resztkowe** splotów 1D z dylatacją 1, 2 i 4. Razem widzą 15 próbek,
   czyli prawie całe okno.
5. **Uwaga czasowa:** sieć sama waży, które chwile okna są ważne, i łączy je
   w jeden wektor.
6. **Dwie głowy:** typ pojazdu (policja, straż, karetka, inne służby, cywilny),
   z którego `p_emergency = 1 − P(cywilny)`, oraz światła, z którego `p_light`.
7. **Kalibracja temperaturą:** logity dzielone przez stałe dobrane na walidacji,
   żeby prawdopodobieństwa były wiarygodne.

### Decyzja w DL Streamerze ([`ev_pipeline/decider.py`](../ev_pipeline/decider.py), wspólna z Pythonem)

Wszystkie gotowe ślady idą do TCN jedną paczką. Potem `score = p_emergency × p_light`
i trzy alarmy z histerezą:

| Alarm | Próg | Dodatkowo |
|---|---|---|
| pojazd na sygnale | `score ≥ 0,40` (`DLS_THRESHOLD`; w Pythonie 0,45) | ≥ 4 oceny TCN, bramka migotania |
| pojazd uprzywilejowany | `p_emergency ≥ 0,85` | — |
| światła | `p_light ≥ 0,55` | ≥ 4 oceny TCN, bramka migotania |

Każdy alarm włącza się po pierwszej ocenie powyżej progu, a gaśnie po 12
kolejnych ocenach poniżej (około 0,8 s). Najwcześniejszy alarm pojawia się po
około 0,8 s od pojawienia się pojazdu: 8 próbek i 4 oceny.

### Dlaczego TCN

* Całe okno liczy się naraz, bez pętli po czasie, więc ma stały i krótki czas
  działania przy 16 śladach naraz i łatwo eksportuje się do OpenVINO.
* Dylatacje pokrywają całe okno w 3 warstwach przy małej liczbie parametrów.
* Jawna gałąź różnic ułatwia wyłapanie migania.
* Dwie głowy pokazują, którego warunku brakuje.

### Trening ([`training/build_sequences.py`](../training/build_sequences.py), [`training/train_temporal.py`](../training/train_temporal.py))

**Start:** od zera, bo sieć jest mała.

**Dane, czyli okna 16 próbek ze śladów pojazdów:**

* `extract`: nagrania są śledzone, a każdy ślad co około 1/15 s opisany
  wektorem ze studenta i cechami migania.
* `assemble`: ślady dostają etykiety i są cięte na okna.
  * Ślad nakładający się (IoU ≥ 0,3) na ręcznie oznaczoną ramkę dostaje jej typ
    pojazdu. Fragmenty po zmianie ID w ByteTracku dziedziczą etykietę.
  * Etykieta świateł: okno jest „włączone” tylko w ręcznie oznaczonych
    przedziałach niebieskiego lub czerwonego migania. Pomarańczowe koguty
    (pomoc drogowa, roboty drogowe) są twardymi przykładami „nie”.
  * Zdjęcia z EVdet są powielane w okna bez żadnej zmiany w czasie.
* Nagrania: 153 długie klipy treningowe, 33 walidacyjne i 33 testowe oraz
  nagrania skrzyżowań jako negatywy. Podział jest po źródłach, żeby ten sam
  film nie trafił do treningu i testu.

**Przebieg** (do 60 epok, zatrzymanie, gdy walidacja przestaje się poprawiać):

* Strata: entropia krzyżowa typu (wygładzanie 0,05) i entropia binarna świateł.
* Równe udziały źródeł niezależnie od liczby okien. Okna z kogutem i okna
  „pojazd uprzywilejowany bez świateł” mają wagę ×3.
* Augmentacje:
  * losowo wypadające próbki;
  * ucięty początek okna (na 25 % okien, jak u świeżo wykrytego pojazdu), żeby
    model wcześnie dawał sensowną ocenę;
  * wyłączanie embeddingu;
  * szum cech.
* Średnia krocząca wag (EMA), kalibracja temperaturą na walidacji, eksport do
  OpenVINO FP32 z dynamicznym rozmiarem paczki.
* Progi decyzji (próg, attack, release, min_updates) są dobierane na realnej
  walidacji (`training/tune_decision.py`), a nie na teście.

### Znana słabość

TCN dostaje wygląd i cechy migania razem i nauczył się skrótu „wygląda jak
pojazd uprzywilejowany = alarm”. Cyfrowe bliźniaki pokazały, że `tcn_lab`
alarmuje prawie tak samo bez sygnału (23 % klatek) i z sygnałem (24 %).
W DL Streamerze ogranicza to bramka migotania dachu, ale tylko bez
`--zero-copy`.

---

## 6. Detektor lamp (nieużywany w DL Streamerze)

YOLO11n douczony na wycinkach dachów (Roboflow „Emergency vehicles”, wycinki
z CARLA, ręczne lampy z nagrań tylko do walidacji;
[`training/train_lamp_detector.py`](../training/train_lamp_detector.py),
[`training/build_lamp_carla.py`](../training/build_lamp_carla.py)). W backendzie
Python rysuje ramkę belki po alarmie i nie wpływa na decyzję. W DL Streamerze
ramka belki jest liczona z maski migania (`fallback_lightbar_box`), więc
w trybie zero-copy jej nie ma.

---

## Różnice względem backendu Python

| | `--backend python` | `--backend dlstreamer` |
|---|---|---|
| Śledzenie | ByteTrack + przekazanie śladu przy zmianie ID | `gvatrack`, bez przekazania |
| Crop studenta | ramka powiększona o 10 % | ramka bez zmian (`gvaclassify`) |
| Próg alarmu „na sygnale” | 0,45 | 0,40 |
| Bramka migotania dachu | wyłączona | 0,03 |
| Detektor lamp | tak (tylko ramka belki) | nie |
| Zero-copy | nie | opcja `--zero-copy`: brak cech migania z pikseli |

## Znany problem do sprawdzenia

W trybie `--zero-copy` siatka migotania się nie liczy, więc energia migotania
zostaje 0, a bramka 0,03 jest włączona (`pipeline.py`: `flicker_gate`
niezależne od `zero_copy`; `decider.py:_update_alarms`). Z kodu wynika, że w tym
trybie alarmy „pojazd na sygnale” i „światła” nie mogą się włączyć. Nie
sprawdzone w działaniu.
