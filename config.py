"""
Application configuration and constants.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
USERS_DB_PATH = os.path.join(BASE_DIR, "users_db.npz")

# YOLO model – downloaded automatically on first run if missing
YOLO_MODEL_NAME = "yolo11n.pt"
YOLO_MODEL_PATH = os.path.join(MODELS_DIR, YOLO_MODEL_NAME)

# InsightFace model pack
INSIGHTFACE_MODEL = "buffalo_l"

# ---------------------------------------------------------------------------
# Emotion / mood detection (HSEmotion ONNX)
# ---------------------------------------------------------------------------
EMOTION_MODEL_NAME = "enet_b0_8_best_afew"
EMOTION_MIN_CONFIDENCE = 0.35
EMOTION_SMOOTHING_FRAMES = 6

# ---------------------------------------------------------------------------
# Face recognition
# ---------------------------------------------------------------------------
COSINE_SIMILARITY_THRESHOLD = 0.60
REQUIRED_CONFIRMATIONS = 2

# Minimum margin between best and second-best match to avoid identity swaps
SIMILARITY_MARGIN = 0.08

# ---------------------------------------------------------------------------
# Enrollment
# ---------------------------------------------------------------------------
ENROLLMENT_SAMPLES = 30
MIN_FACE_SIZE = 80          # minimum face width/height in pixels
USERNAME_MIN_LEN = 2
USERNAME_MAX_LEN = 32

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# COCO class index for "person"
PERSON_CLASS_ID = 0

# ---------------------------------------------------------------------------
# FPS smoothing (exponential moving average factor)
# ---------------------------------------------------------------------------
FPS_SMOOTHING_ALPHA = 0.15

# ---------------------------------------------------------------------------
# GUI – refined dark theme
# ---------------------------------------------------------------------------
COLORS = {
    # Surfaces
    "bg": "#0f1117",
    "bg_elevated": "#161b22",
    "bg_card": "#1c2128",
    "bg_sidebar": "#12151c",
    "border": "#30363d",
    "border_accent": "#388bfd55",

    # Text
    "fg": "#e6edf3",
    "fg_muted": "#8b949e",
    "fg_dim": "#6e7681",

    # Accents
    "accent": "#58a6ff",
    "accent_soft": "#1f6feb",
    "accent_glow": "#388bfd",
    "purple": "#a371f7",
    "cyan": "#39d353",

    # Semantic
    "success": "#3fb950",
    "warning": "#d29922",
    "danger": "#f85149",
    "info": "#58a6ff",

    # Buttons
    "button_bg": "#21262d",
    "button_fg": "#e6edf3",
    "button_hover": "#30363d",
    "button_primary_bg": "#238636",
    "button_primary_hover": "#2ea043",
    "button_danger_bg": "#da3633",
    "button_danger_hover": "#f85149",

    # Camera overlay (BGR)
    "known_box": (137, 180, 250),
    "unknown_box": (243, 139, 168),
    "label_bg_known": (30, 30, 46),
    "label_bg_unknown": (46, 30, 30),

    # Stat card accents
    "card_fps": "#58a6ff",
    "card_known": "#3fb950",
    "card_unknown": "#f85149",
    "card_total": "#a371f7",
    "card_camera": "#d29922",
}

FONTS = {
    "family": "Segoe UI",
    "title": ("Segoe UI", 22, "bold"),
    "subtitle": ("Segoe UI", 10),
    "section": ("Segoe UI", 9, "bold"),
    "body": ("Segoe UI", 10),
    "body_bold": ("Segoe UI", 10, "bold"),
    "stat_value": ("Segoe UI", 20, "bold"),
    "stat_label": ("Segoe UI", 9),
    "button": ("Segoe UI", 10, "bold"),
    "mono": ("Consolas", 10),
}
