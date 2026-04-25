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
    EAR_BLINK_THRESHOLD,
    BLINK_CONSEC_FRAMES,
    BLINK_COOLDOWN_SEC,
    MAR_OPEN_THRESHOLD,
    SCROLL_INTERVAL_SEC,
    NOSE_TIP,
    LEFT_EYE,
    RIGHT_EYE,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    MOUTH_TOP,
    MOUTH_BOTTOM,
)

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")


def _euclidean(a, b):
    return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


class FaceGestureMode:
    def __init__(self):
        base_options = python.BaseOptions(model_asset_path=_MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
        self.ref_x, self.ref_y = 0.5, 0.5
        self._recalibrate = False

        self.left_counter = 0
        self.right_counter = 0
        self.left_cooldown = 0.0
        self.right_cooldown = 0.0

        self.mouth_open = False
        self.last_scroll_t = 0.0

        self.prev_cx, self.prev_cy = 0, 0
        self.history = deque(maxlen=HISTORY_LEN)

        self.action = None
        self.action_display_until = 0.0

        screen_w, screen_h = pyautogui.size()
        self.prev_cx = screen_w // 2
        self.prev_cy = screen_h // 2

    def reset(self):
        self.left_counter = 0
        self.right_counter = 0
        self.left_cooldown = 0.0
        self.right_cooldown = 0.0
        self.mouth_open = False
        self.last_scroll_t = 0.0
        self.history.clear()
        self.action = None
        self.action_display_until = 0.0

    def request_recalibrate(self):
        self._recalibrate = True

    def _ear(self, landmarks, eye_indices, w, h):
        pts = []
        for idx in eye_indices:
            lm = landmarks[idx]
            pts.append((int(lm.x * w), int(lm.y * h)))

        p1, p2, p3, p4, p5, p6 = pts
        v1 = _euclidean(p2, p6)
        v2 = _euclidean(p3, p5)
        horiz = _euclidean(p1, p4)
        if horiz == 0:
            return 1.0, pts
        ear = (v1 + v2) / (2.0 * horiz)
        return ear, pts

    def _mar(self, landmarks, w, h):
        top = landmarks[MOUTH_TOP]
        bottom = landmarks[MOUTH_BOTTOM]
        left = landmarks[MOUTH_LEFT]
        right = landmarks[MOUTH_RIGHT]

        vert = _euclidean(
            (int(top.x * w), int(top.y * h)), (int(bottom.x * w), int(bottom.y * h))
        )
        horiz = _euclidean(
            (int(left.x * w), int(left.y * h)), (int(right.x * w), int(right.y * h))
        )
        if horiz == 0:
            return 0.0
        return vert / horiz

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

    def process(self, bgr_frame):
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.face_landmarker.detect(mp_image)

        status = {
            "face_detected": False,
            "action": None,
            "metrics": {"left_ear": "N/A", "right_ear": "N/A", "mar": "N/A"},
            "cursor": (self.prev_cx, self.prev_cy),
        }

        if not results.face_landmarks:
            return bgr_frame, status

        lm = results.face_landmarks[0]
        status["face_detected"] = True

        screen_w, screen_h = pyautogui.size()

        # ── EAR for both eyes ───────────────────────
        left_ear, left_pts = self._ear(lm, LEFT_EYE, w, h)
        right_ear, right_pts = self._ear(lm, RIGHT_EYE, w, h)
        mar = self._mar(lm, w, h)

        status["metrics"]["left_ear"] = left_ear
        status["metrics"]["right_ear"] = right_ear
        status["metrics"]["mar"] = mar

        # Draw eye and mouth landmarks
        for pt in left_pts + right_pts:
            cv2.circle(bgr_frame, pt, 2, (0, 255, 0), -1)

        mouth_pts = [
            (int(lm[MOUTH_LEFT].x * w), int(lm[MOUTH_LEFT].y * h)),
            (int(lm[MOUTH_RIGHT].x * w), int(lm[MOUTH_RIGHT].y * h)),
            (int(lm[MOUTH_TOP].x * w), int(lm[MOUTH_TOP].y * h)),
            (int(lm[MOUTH_BOTTOM].x * w), int(lm[MOUTH_BOTTOM].y * h)),
        ]
        for pt in mouth_pts:
            cv2.circle(bgr_frame, pt, 2, (0, 255, 255), -1)

        # ── Blink detection ─────────────────────────
        now = time.time()
        left_closed = left_ear < EAR_BLINK_THRESHOLD
        right_closed = right_ear < EAR_BLINK_THRESHOLD

        if left_closed and not right_closed:
            self.left_counter += 1
            if self.left_counter >= BLINK_CONSEC_FRAMES and now > self.left_cooldown:
                pyautogui.click(button="left")
                self.left_cooldown = now + BLINK_COOLDOWN_SEC
                self.action = "LEFT_CLICK"
                self.action_display_until = now + 0.5
        else:
            self.left_counter = 0

        if right_closed and not left_closed:
            self.right_counter += 1
            if self.right_counter >= BLINK_CONSEC_FRAMES and now > self.right_cooldown:
                pyautogui.click(button="right")
                self.right_cooldown = now + BLINK_COOLDOWN_SEC
                self.action = "RIGHT_CLICK"
                self.action_display_until = now + 0.5
        else:
            self.right_counter = 0

        if left_closed and right_closed:
            if now > self.left_cooldown and now > self.right_cooldown:
                pyautogui.doubleClick()
                self.left_cooldown = now + BLINK_COOLDOWN_SEC
                self.right_cooldown = now + BLINK_COOLDOWN_SEC
                self.action = "DOUBLE_CLICK"
                self.action_display_until = now + 0.5

        # ── Mouth open → scroll ─────────────────────
        if mar > MAR_OPEN_THRESHOLD:
            if now - self.last_scroll_t >= SCROLL_INTERVAL_SEC:
                pyautogui.scroll(-3)
                self.last_scroll_t = now
                self.action = "SCROLL_DOWN"
                self.action_display_until = now + 0.5
            self.mouth_open = True
        else:
            self.mouth_open = False

        # ── Head pose → cursor ──────────────────────
        nose = lm[NOSE_TIP]
        nose_x, nose_y = nose.x, nose.y

        if self._recalibrate:
            self.ref_x = nose_x
            self.ref_y = nose_y
            self._recalibrate = False

        dx = nose_x - self.ref_x
        dy = nose_y - self.ref_y

        target_x = screen_w / 2 + dx * SENSITIVITY_X * screen_w
        target_y = screen_h / 2 + dy * SENSITIVITY_Y * screen_h

        cx, cy = self._smooth_cursor(target_x, target_y)
        cx = int(np.clip(cx, 0, screen_w - 1))
        cy = int(np.clip(cy, 0, screen_h - 1))

        pyautogui.moveTo(cx, cy)
        status["cursor"] = (cx, cy)

        # Draw nose tip
        nose_px = int(nose.x * w)
        nose_py = int(nose.y * h)
        cv2.circle(bgr_frame, (nose_px, nose_py), 4, (255, 0, 0), -1)

        status["action"] = self.action
        return bgr_frame, status
