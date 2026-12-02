# Raport nocny 2026-12-02: detektor pojazdów uprzywilejowanych

> **Status: wersja końcowa (07:20 CET).** Obejmuje punkty a1, a2, a3, a4, b4, b5, d1 i weryfikację wyników innych sesji. Pozostałe punkty opisują raporty poniżej.

Raporty sesji równoległych:
- [overnight_20261202_analysis.md](overnight_20261202_analysis.md): c1, c2 (klasyfikacja), c3. Sesja night-analysis.
- [overnight_20261202_closedloop.md](overnight_20261202_closedloop.md): b1, b2, korytarz c2 (sesja night-closedloop; kod na gałęzi `feature/carla-closed-loop`). Pętla MQTT działa end to end (≈0,4 ms); wąskim gardłem jest zasięg detektora: tylko 6 z 15 przejazdów kamerą słupową alarmuje przed linią zatrzymania.
- `overnight_20261202_render.md`: d2, e1 (Blender/Omniverse), sesja night-render. O 07:20 plik był tylko w worktree `cache/wt_render/reports/`, jeszcze nie na main; link zadziała, gdy sesja go wypchnie.

Plan nocy i stan punktów są w [night_plan_20261202.md](night_plan_20261202.md).

## Najważniejsze wnioski

1. **Żaden nowy kandydat nie pokonał `tcn_lab` na real test.** Domyślny model i `EdgeConfig` pozostają bez zmian. Kandydaci leżą w `../cache/night/models/`; ich użycie wymaga zgody.
2. **Cechy migotania bez progu (siatka 2×8 + energia pasma 1–5 Hz, a1) rozwiązują problem fałszywych alarmów przy wyłączonych światłach.** Na 14 dodatkowych rzeczywistych klipach lights-off tcn_lab daje FA na 12/14 klipach, a v2real na 2/14, grid i d1a4band na 3/14. Na CARLA odsetek FA przy wyłączonych światłach spada z 21,6 % (tcn_lab) do 2,7–8 %. Na real test lights-off spada z 1/2 do 0/2. Kosztem jest recall: 50–57 % zamiast 73 %.
3. **Duży spadek valid→test dla `tcn2d`:** recall na valid 81–85 %, na test 50 %. Strumień świateł oparty tylko na zmianach w czasie słabo uogólnia się na nowe klipy.
4. **tcn_lab i modele tcn2d są komplementarne na test** (10 vs 3 unikalne trafienia). Prosta reguła OR jest jednak na valid gorsza od każdego modelu osobno, więc ją odrzucamy.
5. Wynik negatywny: pretrening samonadzorowany (b5) nie pomaga.
6. Działa: nakładka heatmapy migotania (b4) w CLI (`--flicker-heatmap`).

## Protokół

- Strojenie decyzji wyłącznie na real valid: `tune_decision record` → `search` (`--min-threshold 0.2` dla tcn2d).
- Real test uruchamiany raz na kandydata końcowego: `evaluate_e2e --custom`.
- CARLA test osobno (`evaluate_carla`). Liczby z CARLA nie służą do wyboru.
- Baseline `tcn_lab`: thr 0.45, attack 1, release 12, min_updates 6.
- Real test zawiera 30 klipów pozytywnych, 12 skrzyżowań (negatywne) i 2 klipy z wyłączonymi światłami (lights-off). Przy tak małych liczbach różnica 1 klipu to 3,3 pp recall albo 8 pp FA, więc wszystkie różnice należy czytać ostrożnie.
- **Pominięto:** diagnostyczne nagranie wyników na test (`tune_decision record --split test`) zostało zablokowane przez klasyfikator trybu auto. Nie ponawiałem; analiza per klip opiera się na `evaluate_e2e`.

## Punkt 0: rozszerzone cechy flash 12-D (sesja główna)

| Model | Recall | FA skrzyżowania | FA lights-off |
|---|---|---|---|
| tcn | 73 % | 1/12 | 1/2 |
| tcn2d | 40 % | 1/12 | 0/2 |

## a1: siatka migotania bez progu + energia pasma 1–5 Hz

Kod: `ev_pipeline/flicker.py`, `build_sequences extract --flicker-grid`, `TemporalTwoStreamTCN(grid_dim, band)`. Commity 0f10a8d, 070d298 i 13bfe4b.

- Wejście: górne 60 % boxa podzielone na siatkę 2×8. W każdej komórce średnie V, chroma niebieska i chroma czerwona, liczone na bieżącej i poprzedniej klatce wideo (96 wymiarów).
- Kanał różnicy wewnątrzklatkowej.
- Energia pasma 1–5 Hz liczona stałą bazą DFT jako matmul, eksportowalna do OpenVINO.

**Metryki okien:** tcn2d+grid+band osiąga valid AUC 0,924 (ext 12-D: 0,883) i FPR 0 % na zamrożonych oknach. Light recall wynosi 80 % na valid i 50 % na test.

**Real test e2e** (parametry strojone na valid):

| Konfiguracja | Parametry (thr/att/rel/min) | Valid recall | Recall | FA skrzyż. | FA lights-off | TTA | Lokalizacja |
|---|---|---|---|---|---|---|---|
| tcn_lab | 0.45/1/12/6 | – | 73,3 % | 0/12 | 1/2 | 1,53 s | 0,385 |
| gridband | 0.65/1/8/2 | 81,5 % | 56,7 % | 1/12 | 0/2 | 3,07 s | 0,202 |
| grid | 0.55/1/12/1 | 74,1 % | 53,3 % | 1/12 | 0/2 | 2,33 s | 0,202 |
| tcngrid | 0.40/1/3/4 | 63,0 % | 73,3 % | 1/12 | 1/2 | 1,90 s | 0,303 |

**CARLA, odsetek FA przy wyłączonych światłach:**

| Konfiguracja | FA lights-off | Uwagi |
|---|---|---|
| tcn_lab | 21,6 % | zaparkowane 42 % |
| grid | 2,7 % | recall przy włączonych światłach 50 % |
| gridband | 8,1 % | |

## d1 + a4: pary augmentacji (remove/readd/add) + bramka typu

Sesje Codex i Antigravity dokończyły przeniesienie `paired_aug` na main (975ef65) oraz bramkę `min_type_prob`. Zweryfikowałem ich wyniki z plikami `e2e_test.json`.

**v1, real test:**

| Konfiguracja | Thr | Recall | FA skrzyż. | FA lights-off | FA CARLA lights-off |
|---|---|---|---|---|---|
| d1band | 0.75 | 40,0 % | – | – | 13,5 % |
| a4band | 0.80 | 26,7 % | 0/12 | 0/2 | 5,4 % |
| d1a4band | 0.80 | 36,7 % | 0/12 | 0/2 | 5,4 % |
| tcnd1a4 | 0.60 | 76,7 % | 1/12 | 2/2 | – |

**v2, real test** (strojenie tylko na valid, test raz):

| Konfiguracja | Thr | Recall | FA skrzyż. | FA lights-off | TTA | Lokalizacja | FPS (mediana) | FA CARLA lights-off |
|---|---|---|---|---|---|---|---|---|
| tcn_lab | 0.45 | 73,3 % | 0/12 | 1/2 | 1,53 s | 0,385 | 33 | 21,6 % |
| v2band | 0.80 | 50 % | 1/12 | 0/2 | 2,17 s | 0,147 | 90 | 5,4 % (zaparkowane 8 %) |
| v2real | 0.80 | 50 % | 0/12 | 0/2 | 1,20 s | 0,165 | 85 | 8,1 % |
| tcnv2 (bramka 0,9) | 0.40 | 80 % | 2/12 | 1/2 | 2,24 s | 0,330 | 74 | 13,5 % |

Recall tych modeli na valid wynosił 81–85 %, co potwierdza wniosek 3. tcnv2 ma najwyższy recall, ale dwa razy więcej FA na skrzyżowaniach; z tak małymi liczbami nie jest to wyraźna poprawa nad tcn_lab.

Różnice FPS wynikają częściowo z tego, że runy były w różnym czasie na współdzielonym GPU/CPU. Nie należy ich traktować jako pomiaru wydajności.

## Dodatkowy test lights-off: 14 zweryfikowanych klipów rzeczywistych (tylko ewaluacja)

- Skrypt: `training/evaluate_lights_off_extra.py` (sesja główna).
- Klipy: pobrane filmy z a2, ręcznie zweryfikowane jako „światła wyłączone”. Nie były używane do treningu ani strojenia, więc każdy alarm na nich jest fałszywy.
- Parametry decyzji są takie same jak na real test.
- Wyniki: `../cache/night/lights_off_extra/v1.json` (sesja główna) i `v2.json` (moja ewaluacja kandydatów d1a4-v2).

| Konfiguracja | Klipy z FA | Zdarzenia FA/min | Udział klatek z alarmem |
|---|---|---|---|
| tcn_lab (current) | 12/14 (86 %) | 18,1 | 58 % |
| tcngrid | 12/14 | 21,3 | 50 % |
| tcnd1a4 | 10/14 | 12,0 | 31 % |
| tcnv2 (bramka 0,9) | 7/14 | 16,1 | 24 % |
| d1band | 6/14 | 4,7 | 6 % |
| gridband | 4/14 | 5,2 | 7 % |
| v2band | 4/14 | 4,1 | 6 % |
| grid | 3/14 | 1,1 | 1,6 % |
| d1a4band | 3/14 | 0,8 | 2,7 % |
| **v2real** | **2/14** | 1,4 | 3,2 % |

**Wniosek:** real test (lights-off 1/2) mocno zaniżał problem. tcn_lab alarmuje na 86 % zaparkowanych lub jadących pojazdów uprzywilejowanych z wyłączonymi światłami, czyli w praktyce rozpoznaje typ pojazdu, a nie stan świateł. Modele tcn2d (strumień świateł tylko ze zmian w czasie) zmniejszają to do 14–29 %.

Zastrzeżenie: w klipie `lo_pexels_6160050` mogą świecić czerwone narożne lampy; trzeba go sprawdzić ponownie. Alarmują na nim tcn_lab, tcngrid, d1band i tcnv2.

## Decyzja composite: typ z tcn_lab, światła z tcn2d (inna sesja, `../cache/night/composite/`)

- Wynik = P(typ) z tcn_lab × P(światła) z modelu tcn2d.
- Strojone na valid z bramką typu. Na valid obie wersje mają recall 89 %, FA na skrzyżowaniach 9 % i lights-off 1/3; objective ok. 0,71 (najlepszy z całej nocy).

| Konfiguracja | Parametry (thr/att/rel/min/bramka) | Recall | FA skrzyż. | FA lights-off (test) | FA lights-off (14 extra) | TTA | Lokalizacja | CARLA lights-off FA |
|---|---|---|---|---|---|---|---|---|
| tcn_lab | 0.45/1/12/6/– | 73,3 % | 0/12 | 1/2 | 12/14 | 1,53 s | 0,385 | 21,6 % |
| lab_grid | 0.10/1/12/1/0.85 | 66,7 % | 1/12 | 1/2 | 10/14 | 1,47 s | 0,312 | 16,2 % |
| lab_v2band | 0.15/1/12/2/0.85 | 63,3 % | 0/12 | 1/2 | 10/14 | 0,93 s | 0,413 | 13,5 % |

**Wniosek:** composite zachowuje większość recall tcn_lab i ma najlepszy TTA oraz lokalizację (lab_v2band). Prawie nie zmniejsza jednak FA przy wyłączonych światłach (10/14 vs 12/14). Bardzo niski próg (0,10–0,15) sprawia, że o decyzji praktycznie decyduje typ pojazdu. Na CARLA recall przy włączonych światłach jest dla wszystkich wariantów 1/6 (zbiór aktywnych jest bardzo mały).

## OR tcn_lab + v2real

- **Na test (per klip):**
  - tcn_lab łapie 10 klipów, których nie łapie v2real: amerykańskie wozy strażackie ev_003, ev_004 i ev_006 oraz ev_022, ev_024, ev_059, ev_072, ev_111, ev_120 i ev_121.
  - v2real łapie 3 klipy, których nie łapie tcn_lab: ev_066, ev_067 i ev_107.
  - 5 klipów nie łapie żaden z nich.
- **Na valid** (`training/ensemble_or.py`, e87d956):

  | Reguła | Recall | FA skrzyż. | FA lights-off | Objective |
  |---|---|---|---|---|
  | OR (oba modele) | 89 % | 27 % | 2/3 | 0,25 |
  | v2real osobno | – | – | – | 0,51 |
  | tcn_lab osobno | – | – | – | 0,28 |

- Ponowne strojenie v2real wewnątrz OR wybiera próg 0,95, czyli praktycznie wyłącza ten model.
- **Wniosek:** odrzucone. Reguły OR nie uruchamiałem na test.

## b4: nakładka heatmapy migotania (działa)

- Kod: `FlickerHeatmap`, `draw_flicker_heatmap`, `PipelineConfig.flicker_heatmap` i flaga CLI `--flicker-heatmap`.
- Dla aktywnego alarmu rysuje energię 1–5 Hz komórek siatki i dominującą częstotliwość.
- Modele bez siatki (np. tcn_lab) dostają heatmapę zastępczą z masek flash.
- Przykład: `reports/figures/b4_flicker_heatmap_ev012.jpg`. Na ev_012 gridband alarmuje na odległym radiowozie zamiast na wozie strażackim; heatmapa od razu to pokazuje, co potwierdza jej przydatność do diagnostyki.
- Testy: `tests/test_flicker.py` (4 testy). Cały zestaw: 42 testy przechodzą.

## b5: pretrening samonadzorowany strumienia świateł (wynik negatywny)

- Kod: `training/pretrain_flicker.py`, uruchamiany z `train_temporal --init`.
- Zadania pomocnicze:
  - kolejność okna: zachowana, przetasowana lub odwrócona;
  - predykcja następnej siatki.
- Dokładność zadania kolejności: 81 %.

| Wariant (średnia z seedów 0 i 1) | Valid AUC | Test AUC |
|---|---|---|
| z pretreningiem | 0,919 | 0,859 |
| od zera | 0,927 | 0,876 |

Light recall z pretreningiem też był niższy. Nie uruchamiałem e2e.

## a2: filmy z wyłączonymi światłami (pobrane)

- Szczegóły: [candidate_lights_off_videos.md](candidate_lights_off_videos.md).
- Pobrane klipy: 33 moje, 8 pobranych przez sesję główną i 10 z Wikimedia (z autorem i licencją).
- Mniej więcej 17 klipów faktycznie pokazuje pojazd z wyłączonymi światłami. Kilka filmów zatytułowanych „zaparkowana karetka” ma włączone koguty.
- 5 z 7 klipów z Pixabay wygląda na wygenerowane przez AI; nie nadają się do ewaluacji.
- Ewaluację na tych klipach prowadzi osobna sesja (`../cache/night/lights_off_extra/`); wyniki trafią do wersji końcowej, jeśli zdążą.

## a3: automatyczne etykiety świateł z energii 1–5 Hz (Codex)

- Energia 1–5 Hz trafia w 74 z 96 ręcznie oznaczonych przedziałów pozytywnych na valid.
- Brak ręcznie oznaczonych przedziałów negatywnych, więc swoistość jest nieznana.
- **Wniosek:** nie używać do automatycznego etykietowania.

## Co działało, a co nie

**Działało:**
- siatka migotania (a1) jako sposób na FA przy wyłączonych światłach, zarówno na CARLA, jak i na real lights-off;
- heatmapa (b4);
- poprawka `load_light_intervals` (Antigravity, ec72d10): 83 okna z wyłączonymi światłami w train;
- narzędzie OR do szybkiej oceny zestawów.

**Nie działało:**
- uogólnienie tcn2d z valid na test;
- pretrening b5;
- reguła OR;
- a3 jako etykiety automatyczne;
- d1/a4 v1 (bardzo niski recall).

## Prace trwające rano (sesja główna, stan z tablicy agentów o 07:20)

Poniższe wyniki pochodzą od sesji głównej; nie weryfikowałem ich z plikami.

- v4 (trening z bliźniakami Blender bez różnicy globalnej):
  - tcnv4: recall 86,7 %, ale FA na skrzyżowaniach 2/12, lights-off 2/2 i LO-14 12/14. Bliźniaki nie oduczyły jednostrumieniowego tcn skrótu wyglądowego.
  - v4band: recall 36,7 %, 0/12, LO-14 3/14.
- Pilot Omniverse z mocnym błyskiem: modele dwustrumieniowe reagują na kogut (v2band 0 % klatek z alarmem bez sygnału, 40 % z mocnym sygnałem), a tcn_lab alarmuje tak samo z sygnałem i bez (73 %).
- W toku: bramka `min_light_prob` na composite (7876683; z bramką 0,5 pilot daje 7 % / 73 % alarmu bez sygnału / z mocnym sygnałem) oraz trening v5 na renderach fotograficznych. Wyniki mają trafić do raportów sesji głównej.

## Rekomendacje (do decyzji użytkownika)

1. Pozostawić `tcn_lab` jako domyślny model.
2. Jeżeli priorytetem są FA przy pojazdach z wyłączonymi światłami, kandydatem jest `v2real`: 0/12 na skrzyżowaniach, 0/2 lights-off na real test, 2/14 na dodatkowym zbiorze lights-off (tcn_lab: 12/14) i 8 % lights-off na CARLA. Traci jednak około 23 pp recall. Nie wdrażać bez decyzji. Composite (typ z tcn_lab, światła z tcn2d) nie rozwiązuje problemu lights-off (10/14). Kompromisem do zbadania jest composite strojony z twardym ograniczeniem FA na lights-off, np. z wyższym minimalnym progiem świateł.
3. Następny krok: więcej pozytywnych klipów z rzadkimi typami (amerykańskie wozy strażackie, które tcn2d pomija) w train. Stały podział valid/test jest za mały do wiarygodnego porównania; warto rozważyć walidację krzyżową na klipach.
4. Kandydaci (IR) leżą w `../cache/night/models/`. Nic nie zostało zmienione w `models/` ani w domyślnych wartościach `EdgeConfig`.
