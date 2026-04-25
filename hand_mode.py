import cv2
import numpy as np
import time
import os
import pyautogui
from collections import deque

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import (
    SENSITIVITY_X,
    SENSITIVITY_Y,
    EMA_ALPHA,
    HISTORY_LEN,
    PINCH_THRESHOLD,
    FIST_CONSEC_FRAMES,
    THUMB_TIP,
    INDEX_TIP,
    INDEX_PIP,
    MIDDLE_TIP,
    RING_TIP,
    PINKY_TIP,
    THUMB_MCP,
    INDEX_MCP,
    MIDDLE_MCP,
    RING_MCP,
    PINKY_MCP,
)

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")


def _euclidean(a, b):
    return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


class HandGestureMode:
    def __init__(self):
        base_options = python.BaseOptions(model_asset_path=_MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(options)

        self.fist_counter = 0
        self.pinch_active = False
        self.pinch_start = 0.0
        self.drag_mode = False
        self.dragging = False
        self.prev_index_y = 0.0
        self.scroll_velocity = 0.0
        self.last_scroll_t = 0.0

        self.prev_cx, self.prev_cy = 0, 0
        self.history = deque(maxlen=HISTORY_LEN)

        self.action = None
        self.action_display_until = 0.0

        screen_w, screen_h = pyautogui.size()
        self.prev_cx = screen_w // 2
        self.prev_cy = screen_h // 2

    def reset(self):
        self.fist_counter = 0
        self.pinch_active = False
        self.pinch_start = 0.0
        self.drag_mode = False
        self.dragging = False
        self.prev_index_y = 0.0
        self.scroll_velocity = 0.0
        self.last_scroll_t = 0.0
        self.history.clear()
        self.action = None
        self.action_display_until = 0.0

    def _is_finger_extended(self, lm, tip_id, pip_id):
        return lm[tip_id].y < lm[pip_id].y

    def _is_fist(self, lm):
        fingers = [
            (INDEX_TIP, INDEX_MCP),
            (MIDDLE_TIP, MIDDLE_MCP),
            (RING_TIP, RING_MCP),
            (PINKY_TIP, PINKY_MCP),
        ]
        for tip_id, mcp_id in fingers:
            if lm[tip_id].y > lm[mcp_id].y:
                return False
        return True

    def _pinch_distance(self, lm):
        tip_idx = (lm[INDEX_TIP].x, lm[INDEX_TIP].y)
        thumb_idx = (lm[THUMB_TIP].x, lm[THUMB_TIP].y)
        return _euclidean(tip_idx, thumb_idx)

    def _count_extended_fingers(self, lm):
        count = 0
        if self._is_finger_extended(lm, INDEX_TIP, INDEX_PIP):
            count += 1
        if self._is_finger_extended(lm, MIDDLE_TIP, 10):
            count += 1
        if self._is_finger_extended(lm, RING_TIP, 14):
            count += 1
        if self._is_finger_extended(lm, PINKY_TIP, 18):
            count += 1
        return count

    def _smooth_cursor(self, tx, ty):
        self.history.append((tx, ty))
        hist_arr = np.array(self.history, dtype=float)
        mean_x = np.mean(hist_arr[:, 0])
        mean_y = np.mean(hist_arr[:, 1])

        sx = self.prev_cx + EMA_ALPHA * (mean_x - self.prev_cx)
        sy = self.prev_cy + EMA_ALPHA * (mean_y - self.prev_cy)
        self.prev_cx = int(sx)
        self.prev_cy = int(sy)
        return self.prev_cx, self.prev_cy

    def _draw_hand_landmarks(self, frame, landmarks, w, h):
        for lm in landmarks:
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17),
        ]
        for start, end in connections:
            start_lm = landmarks[start]
            end_lm = landmarks[end]
            x1, y1 = int(start_lm.x * w), int(start_lm.y * h)
            x2, y2 = int(end_lm.x * w), int(end_lm.y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    def process(self, bgr_frame):
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.hand_landmarker.detect(mp_image)

        status = {
            "hand_detected": False,
            "action": None,
            "metrics": {"pinch_dist": "N/A", "fist": False},
            "cursor": (self.prev_cx, self.prev_cy),
        }

        if not results.hand_landmarks:
            self.pinch_active = False
            self.drag_mode = False
            self.dragging = False
            return bgr_frame, status

        lm = results.hand_landmarks[0]
        status["hand_detected"] = True

        screen_w, screen_h = pyautogui.size()
        now = time.time()

        # ── Index fingertip → cursor ───────────────
        fx = 1.0 - lm[INDEX_TIP].x
        fy = lm[INDEX_TIP].y
        target_x = fx * screen_w
        target_y = fy * screen_h

        cx, cy = self._smooth_cursor(target_x, target_y)
        cx = int(np.clip(cx, 0, screen_w - 1))
        cy = int(np.clip(cy, 0, screen_h - 1))

        # ── Pinch detection ─────────────────────────
        pinch_dist = self._pinch_distance(lm)
        status["metrics"]["pinch_dist"] = pinch_dist

        if pinch_dist < PINCH_THRESHOLD:
            if not self.pinch_active:
                self.pinch_active = True
                self.pinch_start = now
                self.drag_mode = False
                self.dragging = False
            else:
                if not self.drag_mode and (now - self.pinch_start) >= 0.4:
                    self.drag_mode = True
                    pyautogui.mouseDown(button="left")
                    self.dragging = True
                    self.action = "DRAG"
                    self.action_display_until = now + 0.5
        else:
            if self.pinch_active:
                if not self.drag_mode:
                    pyautogui.click(button="left")
                    self.action = "LEFT_CLICK"
                    self.action_display_until = now + 0.5
                else:
                    if self.dragging:
                        pyautogui.mouseUp(button="left")
                        self.dragging = False
                self.pinch_active = False
                self.drag_mode = False

        # ── Fist detection → right click ────────────
        is_fist = self._is_fist(lm)
        status["metrics"]["fist"] = is_fist

        if is_fist:
            self.fist_counter += 1
        else:
            if self.fist_counter >= FIST_CONSEC_FRAMES:
                pyautogui.click(button="right")
                self.action = "RIGHT_CLICK"
                self.action_display_until = now + 0.5
            self.fist_counter = 0

        # ── Two-finger scroll ───────────────────────
        index_ext = self._is_finger_extended(lm, INDEX_TIP, INDEX_PIP)
        middle_ext = self._is_finger_extended(lm, MIDDLE_TIP, 10)
        ring_folded = lm[RING_TIP].y > lm[RING_MCP].y
        pinky_folded = lm[PINKY_TIP].y > lm[PINKY_MCP].y

        two_finger_scroll = index_ext and middle_ext and ring_folded and pinky_folded

        if two_finger_scroll:
            delta = lm[INDEX_TIP].y - self.prev_index_y
            self.scroll_velocity = self.scroll_velocity * 0.7 + delta * 0.3

            if abs(self.scroll_velocity) > 0.003 and now - self.last_scroll_t >= 0.15:
                if self.scroll_velocity < 0:
                    pyautogui.scroll(3)
                    self.action = "SCROLL_UP"
                else:
                    pyautogui.scroll(-3)
                    self.action = "SCROLL_DOWN"
                self.action_display_until = now + 0.5
                self.last_scroll_t = now

            self.prev_index_y = lm[INDEX_TIP].y
        else:
            self.prev_index_y = lm[INDEX_TIP].y
            self.scroll_velocity = 0.0

        # ── Move mouse ──────────────────────────────
        if not self.dragging:
            pyautogui.moveTo(cx, cy)
        else:
            pyautogui.moveTo(cx, cy)

        status["cursor"] = (cx, cy)

        # Draw landmarks on frame
        self._draw_hand_landmarks(bgr_frame, lm, w, h)

        # Highlight index tip
        idx_px = int((1.0 - lm[INDEX_TIP].x) * w)
        idx_py = int(lm[INDEX_TIP].y * h)
        cv2.circle(bgr_frame, (idx_px, idx_py), 6, (0, 255, 255), -1)

        status["action"] = self.action
        return bgr_frame, status
