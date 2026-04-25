import cv2
import numpy as np
import time

from config import HUD_FACE_COLOR, HUD_HAND_COLOR, HUD_ALERT_COLOR


def _draw_panel_bg(frame, x, y, w, h, alpha=0.55):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 1)


def _put_text(frame, text, x, y, color=(255, 255, 255), scale=0.50, thickness=1):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_hud(frame, status, mode, action_display_until=None):
    h, w = frame.shape[:2]
    now = time.time()

    mode_color = HUD_FACE_COLOR if mode == "face" else HUD_HAND_COLOR
    detected = (
        status.get("face_detected", False)
        if mode == "face"
        else status.get("hand_detected", False)
    )
    cursor = status.get("cursor", (0, 0))
    metrics = status.get("metrics", {})
    action = status.get("action", None)

    # ── Top-Left Panel ──────────────────────────────
    panel_x, panel_y = 10, 10
    panel_w, panel_h = 370, 175
    _draw_panel_bg(frame, panel_x, panel_y, panel_w, panel_h)

    text_x = panel_x + 12
    text_y = panel_y + 22

    _put_text(
        frame,
        f"MODE: {mode.upper()}",
        text_x,
        text_y,
        color=mode_color,
        scale=0.55,
        thickness=2,
    )
    text_y += 22

    det_text = f"Face: Detected" if detected else f"Face: Not Found"
    det_color = (0, 255, 0) if detected else (0, 0, 255)
    _put_text(frame, det_text, text_x, text_y, color=det_color)
    text_y += 22

    if mode == "face":
        ear_l = metrics.get("left_ear", "N/A")
        ear_r = metrics.get("right_ear", "N/A")
        mar = metrics.get("mar", "N/A")
        if isinstance(ear_l, float):
            ear_l = f"{ear_l:.2f}"
        if isinstance(ear_r, float):
            ear_r = f"{ear_r:.2f}"
        if isinstance(mar, float):
            mar = f"{mar:.2f}"
        _put_text(frame, f"L-EAR: {ear_l}   R-EAR: {ear_r}", text_x, text_y)
        text_y += 22
        _put_text(frame, f"MAR: {mar}", text_x, text_y)
    else:
        pinch = metrics.get("pinch_dist", "N/A")
        fist = metrics.get("fist", False)
        if isinstance(pinch, float):
            pinch = f"{pinch:.2f}"
        fist_text = "YES" if fist else "NO"
        fist_color = HUD_ALERT_COLOR if fist else (200, 200, 200)
        _put_text(
            frame,
            f"Pinch: {pinch}   Fist: {fist_text}",
            text_x,
            text_y,
            color=fist_color,
        )

    text_y += 22
    cx, cy = cursor
    _put_text(frame, f"Cursor: ({cx}, {cy})", text_x, text_y)
    text_y += 22

    if action and action_display_until is not None and now < action_display_until:
        _put_text(
            frame,
            f">> {action}",
            text_x,
            text_y,
            color=HUD_ALERT_COLOR,
            scale=0.55,
            thickness=2,
        )

    # ── Bottom Bar ──────────────────────────────────
    bar_h = 60
    bar_y = h - bar_h - 10
    bar_x = 10
    bar_w = w - 20
    _draw_panel_bg(frame, bar_x, bar_y, bar_w, bar_h)

    btext_x = bar_x + 14
    btext_y = bar_y + 20
    _put_text(
        frame,
        "[M] Switch Mode   [C] Calibrate   [Q] Quit",
        btext_x,
        btext_y,
        color=(255, 255, 255),
        scale=0.48,
    )
    btext_y += 20

    if mode == "face":
        _put_text(
            frame,
            "Face: HeadMove=Cursor  L-Blink=LClick  R-Blink=RClick  Mouth=Scroll",
            btext_x,
            btext_y,
            color=HUD_FACE_COLOR,
            scale=0.45,
        )
    else:
        _put_text(
            frame,
            "Hand: IndexMove=Cursor  Pinch=LClick  Fist=RClick  2Finger=Scroll",
            btext_x,
            btext_y,
            color=HUD_HAND_COLOR,
            scale=0.45,
        )

    return frame
