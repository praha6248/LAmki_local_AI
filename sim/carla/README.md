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
