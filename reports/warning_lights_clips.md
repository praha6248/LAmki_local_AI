# Public clips with non-emergency warning lights (2026-12-02)

The valid and test splits contain no active clips of the warning class (tow trucks,
roadworks, municipal vehicles with amber beacons) and no turn-signal / hazard clips.
That makes the light-type classification (c2) impossible to evaluate. 53 public clips
were downloaded from Pexels (Pexels License) into `../dataset_pobrane/warning_lights/`,
about 614 MB at 720p. They are for evaluation only and must never be used for training.

The light state was checked visually on contact sheets, and on zoomed crops around the
frames with the most bright amber pixels (`../cache/night/warning_lights_review/`).
Details per clip, with author, page URL and licence, are in `manifest.json`.

| Class | Active (verified) | Probably active | Unclear | No visible lights | Rejected |
|---|---|---|---|---|---|
| Warning lights (amber beacons, work vehicles) | 5 | 2 | 7 | 29 | 2 |
| Turn signal / hazard lights | 5 | 2 | – | – | 1 |

Notes:

* Verified active warning lights:
  - snowplow tractor (35657858)
  - road maintenance at night (5943571)
  - street sweeper light bar (3999404)
  - cement truck at night roadworks (35039487)
  - snow-removal tractor (6807709)
* Two Canadian snowplows (30433897, 36554482) seem to carry blue lamps on a non-emergency
  vehicle. This is a hard negative for the beacon colour, but still unclear.
* The 29 work vehicles without visible lit lamps are useful as "lights off" negatives
  for false alarms on non-emergency special vehicles.
* Most clips are filmed from the roadside rather than from a dashcam; several are vertical
  (720×1280).
* Next step: a second look at the probably active and unclear clips. Then evaluate c2
  (`training/flash_signature.py`) and false alarms (`training/evaluate_lights_off_extra.py`
  accepts any directory with a list of clips) on the verified subset.
