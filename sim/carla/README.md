# Symulacja całego systemu w CARLA (closed loop)

Pojazd uprzywilejowany → kamera → detektor → sterownik sygnalizacji → zmiana świateł.

1. **Scena.** Skrzyżowanie z sygnalizacją. Kamera to kamerka samochodowa w aucie stojącym na czerwonym
   (tak jak w danych treningowych). Patrzy na przeciwny wlot, z którego nadjeżdża pojazd uprzywilejowany.
2. **Pojazd uprzywilejowany** jedzie przez Traffic Manager, ignoruje światła i włącza sygnał w chwili `--signal-on`.
   Lampy są umieszczone według `generator_syntetyczny/lamp_mounts.json`. Poświata LED pochodzi
   z `beacon_boost.py`, bo własne koguty CARLA są w dzień ledwo widoczne. Opcja `--no-boost` ją wyłącza.
3. **Wykrywanie.** Każda klatka trafia do `detector_worker.py`, który działa jako osobny proces
   w środowisku projektu (`.venv`). Symulacja działa synchronicznie i czeka na wynik detektora,
   więc tempo nie musi być czasem rzeczywistym, a GPU jest dzielone z CARLA.
4. **Sterowanie.** Alarm musi utrzymać się przez `--debounce` klatek. Wtedy sterownik kończy bieżące zielone
   (żółte 2 s, wszystkie czerwone 1 s) i daje zielone wlotowi pojazdu, a pozostałym czerwone
   (`carla.TrafficLight.set_state`). Gdy pojazd opuści skrzyżowanie, sterownik wraca do normalnego cyklu.
5. **Wynik** trafia do katalogu `--out`:
   - `closed_loop.mp4`: po lewej obraz z kamery z ramkami detektora (czerwona: pojazd, żółta: belka;
     szare: ślady z prawdopodobieństwami, zielona: prawda z symulatora). Po prawej widok z góry
     ze stanami sygnalizatorów, torem pojazdu, zegarem i czasami zdarzeń.
   - `events.json`: czasy zdarzeń i opóźnienia: sygnał → widoczny → wykrycie → zielone,
     oraz `green_before_stop_line` (ile sekund przed dojazdem do linii stopu zapaliło się zielone;
     wartość ujemna oznacza, że zielone było za późno).
   - `frames.jsonl`: wynik detektora, prawda i stan sterownika w każdej klatce.

## Uruchomienie

Najpierw uruchom serwer CARLA:

```bash
cd ~/carla/Carla-1.0-Linux-Shipping && ./CarlaUnreal.sh -RenderOffScreen -quality-level=Epic -nosound
```

Potem, z katalogu repozytorium, przez klienta CARLA w jego środowisku:

```bash
~/carla/venv/bin/python sim/carla/closed_loop.py --out output/carla_sim/run1
~/carla/venv/bin/python sim/carla/closed_loop.py --weather night --ev police --out output/carla_sim/night
```

Ważniejsze opcje:
- `--ev ambulance|police|firetruck`
- `--weather clear|cloudy|rain|dusk|night`
- `--approach-m`: odległość startu od linii stopu (dobierana w dół do najdłuższego prostego wlotu)
- `--ev-speed`
- `--alarm lights|vehicle|any`: który alarm detektora uruchamia priorytet (domyślnie `lights`, bo alarm typu pojazdu daje w nocy fałszywe alarmy na zwykłych autach)
- `--debounce`
- `--seed`

## Sterowanie przez MQTT, kierunek i ETA, korytarz (`--control mqtt`, domyślnie)

Od tej wersji detektor i sterownik sygnalizacji rozmawiają tylko przez MQTT, tak jak na skrzyżowaniu:

```
kamera ─► detector_worker.py (węzeł brzegowy J1) ──MQTT lamki/J1/detections──► signal_controller.py ──► carla.TrafficLight
                                                                                  │  lamki/corridor/eta (zielona fala)
                                                                                  └► J2, J3 … (bez własnej kamery)
```

- **Broker.** Jeśli na `--mqtt` (domyślnie `127.0.0.1:18830`) nic nie nasłuchuje, symulacja uruchamia `mosquitto`
  (jeśli jest w systemie), a w przeciwnym razie minimalny broker `mqtt_broker.py` (MQTT 3.1.1, QoS 0/1, retained,
  tylko biblioteka standardowa). Klienci to zwykłe `paho-mqtt`, więc z mosquitto działają bez zmian.
- **Węzeł brzegowy** (`detector_worker.py`, nagłówek `edge`): debounce alarmu, kierunek i ETA każdego śladu
  (`ev_pipeline/approach.py`), jedna wiadomość na klatkę: `alarm`, `ev.direction`, `ev.eta_s`, `ev.speed_mps`,
  `ev.distance_to_stop_m`, `published_unix`.
- **Sterownik** (`signal_controller.py`) to osobny proces i drugi klient CARLA. Daje priorytet tylko wtedy, gdy alarm
  trwa i ślad pojazdu **zbliża się** do skrzyżowania (`--require-approach 1`). Skrzyżowania w dół trasy dostają ETA
  pierwszego (`lamki/corridor/eta`) i wyprzedzają przyjazd o `--lead-s` sekund. Po każdym kroku publikuje
  `lamki/<J>/signal`, a symulacja czeka na tę wiadomość (lockstep), więc przebieg jest powtarzalny.
- **Kierunek i ETA** (`ev_pipeline/approach.py`): szybkość wzrostu ramki daje czas do zderzenia z płaszczyzną kamery,
  a położenie dołu ramki względem horyzontu i linii stopu (rząd obrazu lub wielokąt) daje ETA do linii stopu.
  Z wysokością kamery i ogniskową wychodzi też odległość i prędkość. Ruch poprzeczny szybszy od wzrostu ramki
  oznacza przejazd w poprzek (bez priorytetu). Ocena na `carla_500`: `training/eval_approach.py`.
- **Kamera** `--camera pole`: nieruchoma kamera na skrzyżowaniu, na wysokości kamerki samochodowej, patrzy
  w wlot pojazdu uprzywilejowanego (widok auta, które właśnie przejechało skrzyżowanie). `--camera ego` to dawna
  kamerka auta czekającego po drugiej stronie skrzyżowania (w Town10HD około 45 m dalej, więc pojazd jest mały do końca).
- **Kierowca EV** `--ev-driver pursuit` (domyślnie): własny regulator toru na prostej trasie przez skrzyżowania,
  hamuje przed pojazdami na pasie. Traffic Manager w CARLA 1.0 ignorował `set_path` i skręcał.
- `--corridor N`: N skrzyżowań z sygnalizacją na trasie, kamera tylko na pierwszym. W Town10HD proste korytarze mają
  najwyżej 2 skrzyżowania (np. światła 17 → 10, 58 m).

Wynik dodatkowo: `controller.log`, `controller_msgs.jsonl`, `broker.log`, a w `events.json` sekcje `junctions`
(dla każdego skrzyżowania: żądanie, powód, zielone, przyjazd, `green_before_arrival_s`), `wall_latency_ms`
(detektor, MQTT detektor → sterownik, przetwarzanie sterownika, MQTT sterownik → symulacja) i `eta_eval`.

```bash
~/carla/venv/bin/python sim/carla/closed_loop.py --camera pole --out output/carla_sim/mqtt1
~/carla/venv/bin/python sim/carla/closed_loop.py --camera pole --corridor 2 --weather night --out output/carla_sim/corridor1
```

Python backend aplikacji też publikuje przez MQTT: `python -m ev_pipeline wideo.mp4 --mqtt-address localhost:1883`
(klatki na `lamki/emergency`, zmiany alarmu na `lamki/emergency/alert` z flagą retained).

## Podpięcie innego modelu

Detektor to dowolny obiekt z metodą `detect(frame_bgr) -> list[ev_pipeline.detection.Detection]`.
Opcjonalnie może mieć `start_video(fps)`, `independent_alerts` (alarm pojazdu, alarm świateł) i `track_debug`.
Fabrykę podaje się jako `moduł:funkcja`. Dostaje ona katalog modeli:

```python
# my_models/detector.py
def build(models_dir):
    return MyDetector(models_dir / "my_model.xml")
```

```bash
~/carla/venv/bin/python sim/carla/closed_loop.py --factory my_models.detector:build --models-dir models --out output/carla_sim/new
```

Domyślnie używany jest wariant A (`EmbeddingTemporalDetector`), ten sam co w aplikacji.
Do porównywania modeli warto podawać ten sam `--seed`: scena, ruch i pojazd są wtedy takie same.
