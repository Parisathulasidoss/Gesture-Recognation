# ── Camera ───────────────────────────────────────────
CAM_INDEX = 0
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30

# ── Cursor ───────────────────────────────────────────
SENSITIVITY_X = 2.8
SENSITIVITY_Y = 2.8
EMA_ALPHA = 0.22
HISTORY_LEN = 6

# ── Face Mode thresholds ─────────────────────────────
EAR_BLINK_THRESHOLD = 0.21
BLINK_CONSEC_FRAMES = 2
BLINK_COOLDOWN_SEC = 0.40
MAR_OPEN_THRESHOLD = 0.65
SCROLL_INTERVAL_SEC = 0.28

# ── Hand Mode thresholds ─────────────────────────────
PINCH_THRESHOLD = 0.06
FIST_CONSEC_FRAMES = 3
POINT_SMOOTHING = True

# ── HUD ──────────────────────────────────────────────
HUD_FACE_COLOR = (0, 255, 180)
HUD_HAND_COLOR = (255, 180, 0)
HUD_ALERT_COLOR = (0, 255, 255)

# ── Keys ─────────────────────────────────────────────
KEY_QUIT = ord("q")
KEY_SWITCH = ord("m")
KEY_CALIBRATE = ord("c")

# ── MediaPipe Face Landmarks ─────────────────────────
NOSE_TIP = 4
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_LEFT = 78
MOUTH_RIGHT = 308
MOUTH_TOP = 13
MOUTH_BOTTOM = 14

# ── MediaPipe Hand Landmarks ─────────────────────────
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
INDEX_PIP = 6
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
THUMB_MCP = 2
INDEX_MCP = 5
MIDDLE_MCP = 9
RING_MCP = 13
PINKY_MCP = 17
