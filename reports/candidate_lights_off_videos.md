# Publiczne nagrania pojazdów uprzywilejowanych z wyłączonymi sygnałami (a2, 2026-12-02)

Cel: więcej klipów „pojazd uprzywilejowany, światła wyłączone” (w realnym teście są 2, w valid 3)
do ewaluacji fałszywych alarmów, plus kilka klipów z włączonymi sygnałami jako dodatkowe pozytywy.

**Status pobierania:** użytkownik zgodził się na pobranie wszystkich kandydatów (wiadomość w sesji nocnej).
Pliki leżą w `/home/natalia/Desktop/lamki/dataset_pobrane/lights_off/` (tylko dane; manifest
`manifest.json` z URL-ami i rozmiarami). Nic z tego katalogu nie jest uruchamiane; skrypty czytające go
wołamy przez `python -I` spoza katalogu.

**Stan świateł** sprawdziłem wizualnie na 4 klatkach z każdego klipu (arkusz kontaktowy), a nie tylko po
tytule. Tytuły („parked ambulance”) często kłamią: część klipów pokazuje migające sygnały, więc trafiają
do grupy ON. „verify” = wymaga obejrzenia całości przed etykietowaniem. Klipy nie mają jeszcze etykiet
w `dataset_ujednolicony`; przed użyciem w ewaluacji trzeba je przejrzeć i opisać (klasa, przedziały świateł).

Licencje: Pexels License (darmowa, także komercyjnie, bez atrybucji, nie wolno redystrybuować jako
stockowe pliki); Wikimedia Commons CC BY-SA 3.0 (wymaga atrybucji i tej samej licencji przy
redystrybucji); Mixkit Restricted = wersja 720p tylko do użytku osobistego / niekomercyjnego (do
wewnętrznej ewaluacji badawczej OK, nie do publikowania w zbiorze), wyjątek 5296 na licencji Free.

## Pobrane (33 pliki, ok. 440 MB)

Kolejność: najpierw OFF (cel tego zadania), potem niepewne, na końcu ON.

| # | Direct URL | Title | Source | Duration | Size (MB) | Resolution | Licence | Light state (visual check) | What is visible | Local file |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | https://videos.pexels.com/video-files/6687720/6687720-hd_1920_1080_25fps.mp4 | parked ambulance | Pexels | 11.7 s | 7.0 | 1920x1080 @ 25 fps | Pexels License (free, commercial OK, no attribution) | **OFF** | ambulance van (EU), parked in snow, side | lo_pexels_6687720.mp4 |
| 2 | https://videos.pexels.com/video-files/6687713/6687713-hd_1920_1080_25fps.mp4 | parked ambulance | Pexels | 12.1 s | 6.2 | 1920x1080 @ 25 fps | Pexels License (free, commercial OK, no attribution) | **OFF** | ambulance van (EU, blue bar), parked in snow, front 3/4 | lo_pexels_6687713.mp4 |
| 3 | https://videos.pexels.com/video-files/6825563/6825563-hd_1920_1080_30fps.mp4 | ambulances parked at a hospital | Pexels | 17.2 s | 11.3 | 1920x1080 @ 30 fps | Pexels License (free, commercial OK, no attribution) | **OFF** | 2 ambulances (US), parked at hospital, side, static | lo_pexels_6825563.mp4 |
| 4 | https://videos.pexels.com/video-files/6520321/6520321-hd_1920_1080_24fps.mp4 | ambulance on the road | Pexels | 14.3 s | 4.9 | 1280x720 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **OFF (amber marker lamps)** | ambulance (US), parked then driving away, front + rear | lo_pexels_6520321.mp4 |
| 5 | https://videos.pexels.com/video-files/3940471/3940471-hd_1920_1080_30fps.mp4 | a parked police car in the pedestrian lane | Pexels | 21.7 s | 8.4 | 1280x720 @ 30 fps | Pexels License (free, commercial OK, no attribution) | **OFF** | NYPD car, parked at crossing, front / side close | lo_pexels_3940471.mp4 |
| 6 | https://videos.pexels.com/video-files/15209900/15209900-hd_1920_1080_24fps.mp4 | a DeKalb County police vehicle parked in the middle of the street | Pexels | 30.4 s | 21.9 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **OFF? (verify)** | unmarked police SUV, parked, close side | lo_pexels_15209900.mp4 |
| 7 | https://videos.pexels.com/video-files/29719124/12778471_3840_2160_24fps.mp4 | police car patrolling urban neighborhood | Pexels | 10.8 s | 55.7 | 3840x2160 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **OFF** | police SUV, parked, rear 3/4 view, static | lo_pexels_29719124.mp4 |
| 8 | https://videos.pexels.com/video-files/17418853/17418853-hd_1920_1080_60fps.mp4 | a fire truck is parked on the side of the road | Pexels | 20.6 s | 15.3 | 1920x1080 @ 60 fps | Pexels License (free, commercial OK, no attribution) | **OFF** | fire engine (US), parked kerbside, side view, static camera | lo_pexels_17418853.mp4 |
| 9 | https://videos.pexels.com/video-files/17418789/uhd_60fps.mp4 | a fire truck is parked on the side of the road | Pexels | 14.2 s | 25.2 | 2560x1440 @ 60 fps | Pexels License (free, commercial OK, no attribution) | **OFF** | fire engine (US), parked kerbside, close-ups side/front | lo_pexels_17418789.mp4 |
| 10 | https://videos.pexels.com/video-files/19527848/19527848-hd_1920_1080_24fps.mp4 | a red fire truck parked in front of a building | Pexels | 47.9 s | 28.2 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **OFF** | fire truck (Paris), driving slowly / stopping, side + rear | lo_pexels_19527848.mp4 |
| 11 | https://videos.pexels.com/video-files/15958928/15958928-hd_1920_1080_30fps.mp4 | two fire trucks parked in front of a building | Pexels | 15.1 s | 11.3 | 1920x1080 @ 30 fps | Pexels License (free, commercial OK, no attribution) | **OFF** | 2 fire trucks (TW), parked at station, front/side, close | lo_pexels_15958928.mp4 |
| 12 | https://videos.pexels.com/video-files/6160050/6160050-hd_1920_1080_24fps.mp4 | a fire truck passing by the road | Pexels | 21.5 s | 13.7 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **OFF** | fire engine (US), driving past, front + side | lo_pexels_6160050.mp4 |
| 13 | https://assets.mixkit.co/videos/48355/48355-720.mp4 | Fire truck in the forest to extinguish a fire | Mixkit | 17.5 s | 6.2 | 1280x720 @ 30 fps | Mixkit Restricted (720p, personal/non-commercial) | **OFF** | fire truck, driving in field, side, far | lo_mixkit_48355.mp4 |
| 14 | https://upload.wikimedia.org/wikipedia/commons/d/dd/Police_nationale_x2%2C_Paris_2013.ogv | Police nationale x2, Paris 2013 | Wikimedia Commons | 35.5 s | 32.4 | 1280x720 @ 30 fps | CC BY-SA 3.0 (attribution) | **OFF** | police car (FR), driving past in street, side, small | lo_wiki_police_nationale_x2_paris_2013.ogv |
| 15 | https://videos.pexels.com/video-files/6520435/6520435-hd_1920_1080_24fps.mp4 | parked ambulance | Pexels | 10.5 s | 5.4 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **uncertain (side lamp close-up)** | ambulance side panel close-up, lamps only | lo_pexels_6520435.mp4 |
| 16 | https://videos.pexels.com/video-files/6520447/6520447-hd_1920_1080_24fps.mp4 | close-up video of an ambulance | Pexels | 8.8 s | 5.6 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **steady red bar? (verify)** | ambulance (US), parked, front close-up | lo_pexels_6520447.mp4 |
| 17 | https://assets.mixkit.co/videos/26834/26834-720.mp4 | An ambulance in the streets, tracking shot | Mixkit | 30.0 s | 8.6 | 1280x720 @ 24 fps | Mixkit Restricted (720p, personal/non-commercial) | **uncertain (too small)** | ambulance, aerial top-down tracking | lo_mixkit_26834.mp4 |
| 18 | https://assets.mixkit.co/videos/26833/26833-720.mp4 | Top aerial tracking shot of an ambulance | Mixkit | 27.5 s | 8.5 | 1280x720 @ 24 fps | Mixkit Restricted (720p, personal/non-commercial) | **uncertain (too small)** | ambulance, aerial top-down tracking | lo_mixkit_26833.mp4 |
| 19 | https://assets.mixkit.co/videos/14089/14089-720.mp4 | Ambulance crossing the roads | Mixkit | 20.3 s | 7.5 | 1280x720 @ 25 fps | Mixkit Restricted (720p, personal/non-commercial) | **uncertain (too small)** | ambulance, aerial top-down, crossing junction | lo_mixkit_14089.mp4 |
| 20 | https://assets.mixkit.co/videos/49156/49156-720.mp4 | Fire truck on its way to attend to an emergency | Mixkit | 9.1 s | 3.3 | 1280x720 @ 30 fps | Mixkit Restricted (720p, personal/non-commercial) | **uncertain** | fire truck, close then driving away, rear | lo_mixkit_49156.mp4 |
| 21 | https://videos.pexels.com/video-files/5057511/5057511-hd_1920_1080_25fps.mp4 | an ambulance parked near the highway | Pexels | 9.6 s | 3.3 | 1280x720 @ 25 fps | Pexels License (free, commercial OK, no attribution) | **ON** | ambulance, night street, red lamps lit, front, far | lo_pexels_5057511.mp4 |
| 22 | https://videos.pexels.com/video-files/3371152/3371152-hd_1920_1080_30fps.mp4 | an ambulance ready to respond for medical emergency | Pexels | 15.0 s | 9.7 | 1920x1080 @ 30 fps | Pexels License (free, commercial OK, no attribution) | **ON** | ambulance (CA), night, amber/white flashing, front | lo_pexels_3371152.mp4 |
| 23 | https://videos.pexels.com/video-files/3370924/3370924-hd_1920_1080_24fps.mp4 | an ambulance on a parking lot responding to an emergency | Pexels | 4.8 s | 2.8 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **ON** | ambulance (CA), night, parked, rear red flashing | lo_pexels_3370924.mp4 |
| 24 | https://videos.pexels.com/video-files/3370926/3370926-hd_1920_1080_30fps.mp4 | ambulance (parking lot series) | Pexels | 18.9 s | 14.1 | 1920x1080 @ 30 fps | Pexels License (free, commercial OK, no attribution) | **ON** | ambulance (CA), night, red flashing, rear -> side | lo_pexels_3370926.mp4 |
| 25 | https://videos.pexels.com/video-files/6581006/6581006-hd_1920_1080_24fps.mp4 | parked police cars | Pexels | 31.8 s | 23.4 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **ON** | police cars, night scene, blue/red flashing | lo_pexels_6581006.mp4 |
| 26 | https://videos.pexels.com/video-files/6581288/6581288-hd_1920_1080_24fps.mp4 | police car parked in the middle of the road | Pexels | 25.5 s | 11.4 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **ON** | police car, rear, red/blue bar flashing, far | lo_pexels_6581288.mp4 |
| 27 | https://videos.pexels.com/video-files/6581279/6581279-hd_1920_1080_24fps.mp4 | police car (series 6581xxx) | Pexels | 25.7 s | 9.5 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **ON** | police car, rear, red/blue bar flashing, dusk | lo_pexels_6581279.mp4 |
| 28 | https://videos.pexels.com/video-files/6581004/6581004-hd_1920_1080_24fps.mp4 | police car (series 6581xxx) | Pexels | 25.3 s | 18.8 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **ON** | police scene at night, blue/red, heavy flare | lo_pexels_6581004.mp4 |
| 29 | https://videos.pexels.com/video-files/6581005/6581005-hd_1920_1080_24fps.mp4 | police car (series 6581xxx) | Pexels | 35.7 s | 26.3 | 1920x1080 @ 24 fps | Pexels License (free, commercial OK, no attribution) | **ON** | police SUV, night, blue/red flashing, side | lo_pexels_6581005.mp4 |
| 30 | https://assets.mixkit.co/videos/46936/46936-720.mp4 | Fire truck arriving at the tunnel to conduct the rescue | Mixkit | 21.1 s | 7.9 | 1280x720 @ 25 fps | Mixkit Restricted (720p, personal/non-commercial) | **ON** | fire truck, tunnel, night, red lamps | lo_mixkit_46936.mp4 |
| 31 | https://assets.mixkit.co/videos/5296/5296-1080.mp4 | Firefighters on the street shooting water with their hoses | Mixkit | 13.6 s | 40.8 | 1920x1080 @ 30 fps | Mixkit Stock Video Free License | **ON (blue)** | fire truck at scene, high view, blue beacons | lo_mixkit_5296.mp4 |
| 32 | https://upload.wikimedia.org/wikipedia/commons/e/e8/Unmarked_police_automobiles_in_New_York_City%2C_2011.ogv | Unmarked police automobiles in New York City, 2011 | Wikimedia Commons | 14.5 s | 1.9 | 640x480 @ 15 fps | CC BY-SA 3.0 (attribution) | **ON** | unmarked police cars driving, blue lights | lo_wiki_unmarked_police_automobiles_in_new_york_city_2011.ogv |
| 33 | https://upload.wikimedia.org/wikipedia/commons/f/f7/Toronto_EMS_on_scene.webm | Toronto EMS on scene | Wikimedia Commons | 10.1 s | 1.7 | 1280x720 @ 30 fps | CC BY-SA 3.0 (attribution) | **ON** | ambulance (Toronto), standing, red flashing, front | lo_wiki_toronto_ems_on_scene.webm |

Podsumowanie: **15 klipów OFF** (z czego ok. 10 zaparkowanych i dobrze widocznych z bliska: straż ×5,
karetka ×4, policja ×3), 6 niepewnych (3 lotnicze z pojazdem za małym dla detektora), 13 ON
(głównie noc, policja i karetki US/CA). Widoki to głównie ujęcia z chodnika / statyw, nie dashcam;
skala pojazdu jest zwykle większa niż w naszych klipach drogowych.

## Pobrane przez sesję nadrzędną (przeglądarka), stan świateł sprawdzony tej nocy

| # | Strona klipu | Źródło | Czas | Rozmiar (MB) | Rozdzielczość | Licencja | Stan świateł | Co widać | Plik |
|---|---|---|---|---|---|---|---|---|---|
| 1 | https://coverr.co/videos/mount-sinai-ambulance-zy8okm0vlh | Coverr | 13.9 s | 4.4 | 1280x720 @ 24 fps | Coverr license (free use) | **OFF** | ambulance (NYC), driving in traffic, rear view, dashcam-like height | lo_coverr_mount_sinai_ambulance.mp4 |
| 2 | https://pixabay.com/videos/police-car-city-traffic-police-car-6095/ | Pixabay | 23.3 s | 13.0 | 1920x1080 @ 24 fps | Pixabay Content License | **OFF? (bar looks dim, verify)** | police car (EU, VW), driving towards camera, front | lo_pixabay_police_car_city_6095.mp4 |
| 3 | https://pixabay.com/videos/police-car-highway-emergency-vehicle-184738/ | Pixabay | 26.5 s | 60.9 | 3840x2160 @ 30 fps | Pixabay Content License | **OFF (AI-generated look)** | police car, close side tracking shot | lo_pixabay_police_car_highway_184738.mp4 |
| 4 | https://pixabay.com/videos/ambulance-mountain-road-speed-271854/ | Pixabay | 10.4 s | 24.5 | 3840x2160 @ 30 fps | Pixabay Content License | **ON (AI-generated look)** | ambulance van, driving on mountain road, front, red/blue | lo_pixabay_ambulance_mountain_271854.mp4 |
| 5 | https://pixabay.com/videos/ambulance-emergency-road-traffic-135840/ | Pixabay | 15.4 s | 11.3 | 1920x1080 @ 30 fps | Pixabay Content License | **uncertain (vehicle tiny)** | yellow ambulance far away crossing street | lo_pixabay_ambulance_road_135840.mp4 |
| 6 | https://pixabay.com/videos/ambulance-emergency-vehicle-winter-333354/ | Pixabay | 11.5 s | 19.2 | 2160x3840 @ 30 fps | Pixabay Content License | **ON (AI-generated look; police car, not ambulance)** | police car, front, blue/red bar, wet street, portrait 2160x3840 | lo_pixabay_ambulance_winter_333354.mp4 |
| 7 | https://pixabay.com/videos/police-car-rain-city-street-280915/ | Pixabay | 7.8 s | 20.4 | 3840x2160 @ 30 fps | Pixabay Content License | **ON (AI-generated look)** | police car, front, red/blue flashing, rain | lo_pixabay_police_car_rain_280915.mp4 |
| 8 
Uwaga: 5 z 7 klipów Pixabay wygląda na generowane przez AI (nierealne odbicia, „filmowe” oświetlenie). Do ewaluacji realnego FPR lepiej ich nie mieszać z nagraniami prawdziwymi; Coverr (karetka od tyłu w ruchu, światła wyłączone) jest najbliższy naszym dashcamom.

## Wikimedia Commons, druga próba (generyczny User-Agent, 25 s odstępu), stan świateł sprawdzony

| # | Strona pliku | Autor | Licencja | Czas | Rozmiar (MB) | Rozdzielczość | Stan świateł | Co widać | Plik |
|---|---|---|---|---|---|---|---|---|---|
| 1 | https://commons.wikimedia.org/wiki/File:Iveco_Feuerwehrfahrzeug,_Füssen.webm | Morn | CC BY-SA 4.0 | 16.5 s | 4.2 | 1280x720 @ 30 fps | **OFF? (verify)** | fire engine (DE, ladder), turning at roundabout, side | lo_wiki_iveco_feuerwehrfahrzeug_f_ssen.webm |
| 2 | https://commons.wikimedia.org/wiki/File:MAN_Feuerwehrfahrzeug,_Füssen.webm | Morn | CC BY-SA 4.0 | 15.1 s | 3.9 | 1280x720 @ 30 fps | **OFF? (verify)** | fire engine (AT/DE), driving past, front/side | lo_wiki_man_feuerwehrfahrzeug_f_ssen.webm |
| 3 | https://commons.wikimedia.org/wiki/File:Emergency_service_vehicle_in_Ljubljana_Centre.ogv | MZaplotnik | CC BY-SA 3.0 | 20.2 s | 24.8 | 1280x720 @ 30 fps | **uncertain** | emergency SUV (SI), slowly through pedestrian zone | lo_wiki_emergency_service_vehicle_in_ljubljana_centre.ogv |
| 4 | https://commons.wikimedia.org/wiki/File:VSAV_et_SMUR_en_intervention,_Poissy_-_Yvelines.ogg | Kevin.B | CC BY-SA 4.0 | 9.9 s | 2.8 | 1920x1080 @ 30 fps | **uncertain** | fire ambulance VSAV + SMUR car (FR), driving past, side | lo_wiki_vsav_et_smur_en_intervention_poissy_yvelines.ogg |
| 5 | https://commons.wikimedia.org/wiki/File:Testování_automobilového_žebříku.ogv | Lukáš Mižoch | CC BY 3.0 cz | 14.3 s | 7.0 | 480x640 @ 20 fps | **uncertain (far, stationary)** | fire truck with extended ladder, far, portrait 480x640 | lo_wiki_testov_n_automobilov_ho_eb_ku.ogv |
| 6 | https://commons.wikimedia.org/wiki/File:Tower_Ladder_FDNY_2011.theora.ogv | Kevin.B | CC BY-SA 3.0 | 20.4 s | 10.8 | 640x480 @ 15 fps | **uncertain** | FDNY tower ladder, driving through junction, side | lo_wiki_tower_ladder_fdny_2011_theora.ogv |
| 7 | https://commons.wikimedia.org/wiki/File:Renault_Master_police_nationale,_Paris_2013.ogv | Kevin.B | CC BY-SA 3.0 | 10.1 s | 9.9 | 1280x720 @ 30 fps | **ON (blue)** | police vans (FR), night/dusk, driving | lo_wiki_renault_master_police_nationale_paris_2013.ogv |
| 8 | https://commons.wikimedia.org/wiki/File:Mercedes-Benz_Vito_Politi_-_Oslo.ogg | Kevin.B | CC BY-SA 4.0 | 5.3 s | 1.8 | 1920x1080 @ 30 fps | **ON (blue)** | police van (NO), standing, side | lo_wiki_mercedes_benz_vito_politi_oslo.ogg |
| 9 | https://commons.wikimedia.org/wiki/File:Police_municipale_de_Poissy_en_intervention.ogg | Kevin.B | CC BY-SA 4.0 | 6.8 s | 2.8 | 1920x1080 @ 30 fps | **ON (blue)** | municipal police car (FR), parked, front 3/4 | lo_wiki_police_municipale_de_poissy_en_intervention.ogg |
| 10 | https://commons.wikimedia.org/wiki/File:Akuttbil,_Ambulance_Volvo_in_Oslo_(2021).ogg | Kevin.B | CC BY-SA 4.0 | 6.8 s | 7.1 | 1920x1080 @ 30 fps | **ON (blue)** | ambulance car (NO), driving past | lo_wiki_akuttbil_ambulance_volvo_in_oslo_2021.ogg |

Atrybucja (autor, licencja, URL) jest w `manifest_wiki.json`; CC BY-SA wymaga jej przy każdej redystrybucji.


## Nie pobrane / do decyzji

| Kandydat | Źródło | Powód |
|---|---|---|
| https://www.pexels.com/video/19969418/ | Pexels | to zdjęcie, nie wideo (usunięte) |
| Mixkit: 49157, 49158, 5280 (straż), 4290 (policja) | Mixkit | nie sprawdzone; 720p Restricted |

## Dalsze źródła (nie przeszukane tej nocy)

* YouTube: kanały „parked ambulance walkaround”, przeglądy wozów strażackich na dniach otwartych, dashcamy
  z polskich miast (licencja standardowa YouTube: pobieranie niezgodne z ToS bez zgody autora, więc tylko
  za zgodą autora lub przez YouTube Data API bez pobierania).
* Mapillary / KartaView (CC BY-SA): zdjęcia sekwencyjne z ulic, wyszukiwanie po obiektach „emergency
  vehicle” wymaga konta i API; sekwencje ~1-2 fps, więc tylko do testu wyglądu, nie migania.
* BDD100K / Cityscapes: znane zbiory dashcam, licencje akademickie, bez etykiety „uprzywilejowany”.
