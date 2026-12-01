# LAmki – RESCUE LENS

LAmki analizuje nagrania drogowe i zgłasza dwa osobne alarmy: **pojazd uprzywilejowany**
i **włączone światła ostrzegawcze**. Aplikacja i CLI używają wariantu **A z modelem tcn_lab**.

## Uruchomienie

Z katalogu repozytorium, w środowisku z zależnościami z `requirements.txt`:

```bash
python -m src.evd.app
python -m ev_pipeline data/video.mp4 --no-display --json output/video.jsonl
```

Aplikacja zapisuje wyniki w `output/app/`. CLI zapisuje je domyślnie w `output/`.
Do szybkiej próby dodaj `--max-frames 120`. Opcja `--no-video` zapisuje sam raport,
a `--realtime` utrzymuje tempo nagrania przy podglądzie.

<details>
<summary>Uruchomienie w Dockerze</summary>

Skopiuj nagranie do `data/`:

```bash
docker compose run --rm pipeline data/video.mp4 --no-display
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
