# Gesture Recognition System — Implementation Specification
> Human-Computer Interaction via Computer Vision  
> Dual-mode: Face Gestures & Hand Gestures with runtime switching

---

## 1. Project Overview

Build a real-time gesture-based HCI system using a webcam that lets the user control their computer (mouse movement, clicks, scrolling) using either **facial gestures** or **hand gestures**. The user can switch between modes at any time using a keyboard shortcut or an on-screen button.

### Goals
- Replace mouse input entirely using non-contact gestures
- Support two gesture modes: **Face Mode** and **Hand Mode**
- Allow real-time mode switching without restarting
- Display a live HUD with mode indicator, metrics, and active action feedback
- Include calibration support for Face Mode

---

## 2. Tech Stack

| Layer | Library |
|---|---|
| Computer Vision | `opencv-python` |
| Gesture Detection | `mediapipe` |
| Mouse Control | `pyautogui` |
| Numerics | `numpy` |
| Language | Python 3.10+ |

### Install
```
pip install opencv-python mediapipe pyautogui numpy
```

---

## 3. File Structure

```
gesture_hci/
├── main.py                  # Entry point — video loop, key handling, mode switching
├── gesture_controller.py    # Abstract base + mode switcher
├── face_mode.py             # FaceGestureMode class
├── hand_mode.py             # HandGestureMode class
├── hud.py                   # HUD drawing utilities
├── config.py                # All tunable constants
└── requirements.txt
```

---

## 4. Config (`config.py`)

Define all tunable values here. No magic numbers anywhere else.

```python
# ── Camera ───────────────────────────────────────────
CAM_INDEX     = 0
CAM_WIDTH     = 640
CAM_HEIGHT    = 480
CAM_FPS       = 30

# ── Cursor ───────────────────────────────────────────
SENSITIVITY_X       = 2.8
SENSITIVITY_Y       = 2.8
EMA_ALPHA           = 0.22   # Smoothing weight (lower = smoother)
HISTORY_LEN         = 6      # Rolling average window

# ── Face Mode thresholds ─────────────────────────────
EAR_BLINK_THRESHOLD  = 0.21  # Eye Aspect Ratio — blink trigger
BLINK_CONSEC_FRAMES  = 2     # Min frames eye must be closed
BLINK_COOLDOWN_SEC   = 0.40  # Prevents rapid re-fire
MAR_OPEN_THRESHOLD   = 0.65  # Mouth Aspect Ratio — open trigger
SCROLL_INTERVAL_SEC  = 0.28  # Seconds between scroll ticks

# ── Hand Mode thresholds ─────────────────────────────
PINCH_THRESHOLD       = 0.06  # Normalized distance — index + thumb
FIST_CONSEC_FRAMES    = 3     # Frames fist must be held
POINT_SMOOTHING       = True  # Apply EMA to index fingertip

# ── HUD ──────────────────────────────────────────────
HUD_FACE_COLOR  = (0, 255, 180)   # Teal
HUD_HAND_COLOR  = (255, 180, 0)   # Amber
HUD_ALERT_COLOR = (0, 255, 255)   # Yellow for active action

# ── Keys ─────────────────────────────────────────────
KEY_QUIT       = ord('q')
KEY_SWITCH     = ord('m')    # Switch mode
KEY_CALIBRATE  = ord('c')    # Face mode only — recalibrate
```

---

## 5. MediaPipe Landmark Reference

### Face Mesh (468 landmarks + iris refinement)
```
NOSE_TIP     = 4
LEFT_EYE     = [33, 160, 158, 133, 153, 144]   # 6-point EAR model
RIGHT_EYE    = [362, 385, 387, 263, 373, 380]
MOUTH_LEFT   = 78
MOUTH_RIGHT  = 308
MOUTH_TOP    = 13
MOUTH_BOTTOM = 14
```

### Hand Landmarks (21 landmarks per hand)
```
WRIST         = 0
THUMB_TIP     = 4
INDEX_TIP     = 8
INDEX_PIP     = 6
MIDDLE_TIP    = 12
RING_TIP      = 16
PINKY_TIP     = 20
THUMB_MCP     = 2
INDEX_MCP     = 5
MIDDLE_MCP    = 9
RING_MCP      = 13
PINKY_MCP     = 17
```

---

## 6. Core Algorithms

### 6.1 Eye Aspect Ratio (EAR)
Used to detect blinks. Computes ratio of vertical eye openness to horizontal width.

```
Given 6 eye landmarks: p1 (left), p2, p3 (top pair), p4 (right), p5, p6 (bottom pair)

EAR = (dist(p2, p6) + dist(p3, p5)) / (2 * dist(p1, p4))

Blink detected when: EAR < EAR_BLINK_THRESHOLD for >= BLINK_CONSEC_FRAMES
```

- Left blink only (right eye open) → Left Click
- Right blink only (left eye open) → Right Click
- Both blink simultaneously → Double Click (optional)

### 6.2 Mouth Aspect Ratio (MAR)
Used to detect mouth open gesture.

```
MAR = dist(MOUTH_TOP, MOUTH_BOTTOM) / dist(MOUTH_LEFT, MOUTH_RIGHT)

Mouth open when: MAR > MAR_OPEN_THRESHOLD
```

- Sustained mouth open → Scroll Down (fires every SCROLL_INTERVAL_SEC)

### 6.3 Head Pose → Cursor (Face Mode)
Map nose tip position to screen cursor using calibrated reference point.

```
1. Capture normalized nose tip position: (nose_x, nose_y)  ∈ [0.0, 1.0]
2. Compute offset from calibrated center: dx = nose_x - ref_x
                                          dy = nose_y - ref_y
3. Map to screen:
   target_x = screen_w/2 + dx * SENSITIVITY_X * screen_w
   target_y = screen_h/2 + dy * SENSITIVITY_Y * screen_h
4. Apply EMA smoothing:
   smooth_x = prev_x + EMA_ALPHA * (mean(history_x) - prev_x)
5. Clamp to screen bounds and move mouse
```

Calibration: When user presses 'C', set (ref_x, ref_y) = current nose position. This becomes the new "resting" position that maps to screen center.

### 6.4 Index Fingertip → Cursor (Hand Mode)
Map the index fingertip landmark position directly to screen coordinates.

```
1. Get INDEX_TIP normalized position: (fx, fy)
2. Mirror horizontally: fx = 1.0 - fx  (since frame is flipped)
3. Map to screen:
   target_x = fx * screen_w
   target_y = fy * screen_h
4. Apply EMA smoothing (same algorithm as face mode)
5. Move mouse
```

### 6.5 Pinch Detection (Hand Mode)
Detect pinch between index finger tip and thumb tip.

```
pinch_dist = euclidean(INDEX_TIP, THUMB_TIP)  # normalized coords

Pinch active when: pinch_dist < PINCH_THRESHOLD
```

- Single pinch (release) → Left Click
- Hold pinch + move → Click and Drag

### 6.6 Fist Detection (Hand Mode)
Check if all fingertips are below their respective MCP knuckles (folded).

```
For each finger in [INDEX, MIDDLE, RING, PINKY]:
    folded = tip.y > mcp.y  (in image coords, y increases downward)

Fist = all four fingers folded

Fist held for FIST_CONSEC_FRAMES → Right Click (on release)
```

### 6.7 Two-Finger Scroll (Hand Mode)
Detect vertical movement of index + middle fingers extended together.

```
1. Check: INDEX_TIP and MIDDLE_TIP both raised (y < PIP y)
   and RING, PINKY are folded
2. Track y-position of INDEX_TIP across frames
3. Moving up   → pyautogui.scroll(+3)
4. Moving down → pyautogui.scroll(-3)
5. Apply velocity threshold to avoid jitter
```

---

## 7. Class Designs

### 7.1 `GestureMode` (Abstract Base)

```python
class GestureMode:
    def reset(self): ...
    def process(self, bgr_frame) -> tuple[np.ndarray, dict]:
        """
        Process a single BGR frame.
        Returns: (annotated_frame, status_dict)
        status_dict keys:
            'face_detected' or 'hand_detected': bool
            'action': str or None   (e.g. 'LEFT_CLICK', 'SCROLL_UP')
            'metrics': dict         (EAR, MAR, pinch_dist, etc.)
            'cursor': (x, y)
        """
```

### 7.2 `FaceGestureMode(GestureMode)`

Internal state:
```
face_mesh       — mp.solutions.face_mesh.FaceMesh instance
ref_x, ref_y    — calibration reference (default 0.5, 0.5)
left_counter    — frames left eye has been closed
right_counter   — frames right eye has been closed
left_cooldown   — timestamp of last left click
right_cooldown  — timestamp of last right click
mouth_open      — bool
last_scroll_t   — timestamp of last scroll
prev_cx, prev_cy— smoothed cursor position
history         — deque of recent target positions
```

Key methods:
- `request_recalibrate()` — flag to update ref point on next frame
- `_ear(landmarks, eye_indices, w, h) -> (float, list[tuple])` — compute EAR + pixel points
- `_mar(landmarks, w, h) -> float` — compute MAR
- `_smooth_cursor(tx, ty) -> (int, int)` — EMA + history smooth

### 7.3 `HandGestureMode(GestureMode)`

Internal state:
```
hands           — mp.solutions.hands.Hands instance
fist_counter    — frames fist has been held
pinch_active    — bool (currently pinching)
pinch_start     — timestamp pinch began
drag_mode       — bool
prev_index_y    — for scroll gesture delta tracking
scroll_velocity — running average of y-delta for scroll
prev_cx, prev_cy— smoothed cursor
history         — deque
```

Key methods:
- `_is_finger_extended(lm, tip_id, pip_id) -> bool`
- `_is_fist(lm) -> bool`
- `_pinch_distance(lm) -> float` — normalized distance
- `_count_extended_fingers(lm) -> int`
- `_smooth_cursor(tx, ty) -> (int, int)`

### 7.4 `GestureController`

Owns both mode instances. Exposes:
```python
class GestureController:
    current_mode: str   # "face" | "hand"
    face_mode: FaceGestureMode
    hand_mode: HandGestureMode

    def switch_mode(self):
        """Toggle between face and hand. Call reset() on incoming mode."""

    def process(self, frame) -> tuple[np.ndarray, dict]:
        """Delegate to active mode."""

    def calibrate(self):
        """Forward to face_mode.request_recalibrate()."""
```

---

## 8. HUD Design (`hud.py`)

Draw onto the annotated frame before display. The HUD has two panels:

### Top-Left Panel — Live Metrics
```
┌─────────────────────────────────────┐
│  MODE: [FACE / HAND]  (color-coded) │
│  Face: Detected ✓ / Not Found ✗     │
│  L-EAR: 0.28   R-EAR: 0.31         │  ← Face mode only
│  MAR: 0.22                          │  ← Face mode only
│  Pinch: 0.04   Fist: NO             │  ← Hand mode only
│  Cursor: (934, 512)                 │
│  >> LEFT_CLICK                      │  ← Flashes on action (yellow)
└─────────────────────────────────────┘
```

### Bottom Bar — Controls Legend
```
┌────────────────────────────────────────────────────┐
│  [M] Switch Mode  [C] Calibrate  [Q] Quit          │
│  Face: HeadMove=Cursor  L-Blink=LClick  Mouth=Scroll│
│  Hand: IndexMove=Cursor  Pinch=LClick  Fist=RClick  │
└────────────────────────────────────────────────────┘
```

Implementation notes:
- Draw a semi-transparent black rectangle behind each panel using `cv2.addWeighted`
- Use `cv2.FONT_HERSHEY_SIMPLEX` at scale 0.50–0.55
- Action text flashes for ~0.5s then clears (track `action_display_until` timestamp)
- Mode label uses `HUD_FACE_COLOR` or `HUD_HAND_COLOR` from config

---

## 9. Main Loop (`main.py`)

```python
def main():
    1. Print startup banner with controls summary
    2. Open webcam: cv2.VideoCapture(CAM_INDEX)
       Set CAM_WIDTH, CAM_HEIGHT, CAM_FPS via cap.set()
    3. Instantiate GestureController
    4. Loop:
        a. cap.read() → ret, frame
        b. Flip frame horizontally: cv2.flip(frame, 1)
        c. controller.process(frame) → annotated_frame, status
        d. draw_hud(annotated_frame, status, controller.current_mode)
        e. cv2.imshow("Gesture HCI", annotated_frame)
        f. key = cv2.waitKey(1) & 0xFF
           - 'q' → break
           - 'm' → controller.switch_mode()
           - 'c' → controller.calibrate()
    5. cap.release(), cv2.destroyAllWindows()
```

---

## 10. Gesture → Action Map (Summary)

### Face Mode
| Gesture | Detection | Action |
|---|---|---|
| Head moves left/right/up/down | Nose tip offset from ref | Move cursor |
| Left eye blink (right eye open) | Left EAR < threshold | Left Click |
| Right eye blink (left eye open) | Right EAR < threshold | Right Click |
| Both eyes blink | Both EAR < threshold | Double Click |
| Mouth open + held | MAR > threshold | Scroll Down (continuous) |

### Hand Mode
| Gesture | Detection | Action |
|---|---|---|
| Index finger point + move | INDEX_TIP position | Move cursor |
| Pinch (index + thumb) | Pinch distance < threshold | Left Click |
| Pinch + hold + move | Pinch active + cursor delta | Click & Drag |
| Fist (all fingers closed) | All fingertips below MCP | Right Click |
| Two fingers up + swipe up | Index + Middle extended, y-delta | Scroll Up |
| Two fingers up + swipe down | Index + Middle extended, y-delta | Scroll Down |

---

## 11. Implementation Steps (Build Order)

1. **`config.py`** — Write all constants first. Nothing else imports before this.
2. **`hud.py`** — Write `draw_hud(frame, status, mode)` with static layout. Test with dummy data.
3. **`face_mode.py`** — Implement `FaceGestureMode`:
   - Start with head tracking only (cursor movement)
   - Add blink detection
   - Add mouth open + scroll
   - Add calibration
4. **`hand_mode.py`** — Implement `HandGestureMode`:
   - Start with index fingertip cursor
   - Add pinch click
   - Add fist right-click
   - Add two-finger scroll
5. **`gesture_controller.py`** — Implement `GestureController` wrapping both modes
6. **`main.py`** — Video loop with key handling and mode switching
7. **Test & tune** thresholds in `config.py` for your webcam and lighting

---

## 12. Edge Cases & Robustness

- **No face/hand detected**: Keep cursor at last known position. Show "Not Found" in HUD. Do not throw errors.
- **Lighting changes**: MediaPipe handles this well, but recommend user stays in stable lighting.
- **Accidental blinks (Face Mode)**: The `BLINK_COOLDOWN_SEC` prevents rapid re-fires. `BLINK_CONSEC_FRAMES` prevents single-frame noise.
- **Cursor jitter**: Use both rolling average history AND EMA together. Tune `EMA_ALPHA` lower for smoother but laggier movement.
- **Screen bounds**: Always `np.clip(cursor_x, 0, screen_w - 1)`.
- **pyautogui failsafe**: Set `pyautogui.FAILSAFE = False` to prevent crash when cursor hits screen corner.
- **Mode switch mid-gesture**: Call `reset()` on the incoming mode to clear all counters and booleans.
- **Hand Mode with multiple hands**: Restrict to `max_num_hands=1`. Use the first detected hand only.
- **Drag detection**: Set a minimum pinch hold duration (e.g. 0.4s) before activating drag mode to distinguish from a normal click.

---

## 13. `requirements.txt`
```
opencv-python>=4.8.0
mediapipe>=0.10.0
pyautogui>=0.9.54
numpy>=1.24.0
```

---

## 14. Prompt Instruction for Code Generation

> Implement the full system described above exactly as specified. Follow the file structure in Section 3. Use all landmark indices from Section 5 verbatim. Implement every algorithm in Section 6 with the formulas given. Class interfaces must match Section 7 exactly. The HUD must match Section 8. Build in the order specified in Section 11. Apply all edge cases from Section 12. Do not skip any file. Do not merge files. Do not add external dependencies beyond `requirements.txt`.
