"""All thresholds and paths in one place."""
from dataclasses import dataclass


@dataclass
class Config:
    # --- models (paths relative to the repo root) ---
    detector_model: str = "models/yolo26s_openvino_model"   # fallback: yolo26s.pt (downloaded automatically)
    clip_model: str = "models/clip_vision_ov/model.xml"     # zero-shot vehicle type (no training)
    clip_text: str = "models/clip_text_embeds.npz"
    dinov2_model: str = "models/dinov2_small_ov/model.xml"  # embeddings for the trained classifier
    classifier_path: str = "models/type_classifier.pkl"
    type_backend: str = "auto"      # auto | dinov2 | clip | none

    # --- devices (CPU / GPU / NPU); unavailable ones fall back NPU -> GPU -> CPU ---
    detector_device: str = "GPU"
    appearance_device: str = "GPU"
    imgsz: int = 640

    # --- detection ---
    vehicle_classes: tuple = (2, 3, 5, 7)  # COCO: car, motorcycle, bus, truck
    det_conf: float = 0.2           # deliberately low: extra boxes are dropped for lack of flashing
    detect_every_n: int = 1         # 2-3 = run YOLO every N frames, boxes are extrapolated in between

    # --- vehicle type classifier ---
    type_every_n: int = 5           # run CLIP/DINOv2 every N frames per track
    type_history: int = 8           # predictions kept per track (weighted by crop size and recency)
    type_recency: float = 0.8       # weight multiplier per older prediction
    type_min_conf: float = 0.35     # min. confidence of an emergency class
    civilian_veto_conf: float = 0.65  # a confident "civilian" blocks the alert
    small_box_px: int = 0           # >0: vehicles lower than this ignore the type (off: caused false alerts)
    small_box_flash_score: float = 0.75

    # --- flashing analysis (OpenCV HSV: H 0..179) ---
    roof_fraction: float = 0.45     # upper part of the vehicle box
    roof_expand_up: float = 0.15    # ROI extended upwards (the light bar sticks out)
    box_smooth: float = 1.0         # EMA of the box used for the ROI (1.0 = follow the detector)
    sat_min: int = 80               # lowered for pale blue LEDs in daylight
    val_min: int = 100
    blue_h: tuple = (95, 130)
    red_h: tuple = (0, 8, 165, 179)  # two ranges
    amber_h: tuple = (10, 30)
    flash_window_s: float = 0.7     # temporal analysis window
    presence_min: float = 0.004     # min. share of flashing pixels in the ROI
    min_blob_cells: int = 4         # min. size of a flashing blob (64x32 grid over the ROI)
    min_coherence: float = 0.8      # how much a blob blinks "as one" (0.5 = random, 1 = perfect)
    rel_amp_min: float = 0.45       # min. amplitude of the flashing signal (0..1); steady colour ~0
    min_transitions: int = 2        # on/off transitions within the window
    early_transitions: int = 0      # 1 = alert after the first switch-on (lower TTAL, more false alerts)
    early_type_conf: float = 0.6

    # --- decision ---
    min_flash_score: float = 0.6    # min. flashing quality (amplitude, transitions, alternation)
    min_frames_on: int = 2          # consecutive frames meeting all conditions
    hold_s: float = 1.0             # keep the alert this long after the last flash
    strict_without_type: bool = True  # without a classifier: require alternating or blue+red flashing

    # --- drawing ---
    draw_all_vehicles: bool = True
    debug: bool = False             # draw flashing values above every vehicle
