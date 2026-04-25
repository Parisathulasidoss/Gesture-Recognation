import cv2
import sys
import os
import pyautogui

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    CAM_INDEX,
    CAM_WIDTH,
    CAM_HEIGHT,
    CAM_FPS,
    KEY_QUIT,
    KEY_SWITCH,
    KEY_CALIBRATE,
)
from gesture_controller import GestureController
from hud import draw_hud

pyautogui.FAILSAFE = False


def print_banner():
    print("=" * 50)
    print("  Gesture Recognition System — HCI")
    print("=" * 50)
    print()
    print("  Controls:")
    print("    [M]  Switch Mode (Face <-> Hand)")
    print("    [C]  Calibrate (Face Mode only)")
    print("    [Q]  Quit")
    print()
    print("  Face Mode:")
    print("    Head Move  → Cursor")
    print("    L-Blink    → Left Click")
    print("    R-Blink    → Right Click")
    print("    Both Blink → Double Click")
    print("    Mouth Open → Scroll Down")
    print()
    print("  Hand Mode:")
    print("    Index Move → Cursor")
    print("    Pinch      → Left Click")
    print("    Pinch Hold → Drag")
    print("    Fist       → Right Click")
    print("    2-Finger   → Scroll")
    print()
    print("  Starting camera...")
    print("-" * 50)


def main():
    print_banner()

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)

    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    controller = GestureController()
    action_display_until = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame.")
            break

        frame = cv2.flip(frame, 1)

        annotated_frame, status = controller.process(frame)

        import time

        action = status.get("action", None)
        if action:
            action_display_until = time.time() + 0.5

        draw_hud(annotated_frame, status, controller.current_mode, action_display_until)

        cv2.imshow("Gesture HCI", annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == KEY_QUIT:
            break
        elif key == KEY_SWITCH:
            controller.switch_mode()
        elif key == KEY_CALIBRATE:
            controller.calibrate()

    cap.release()
    cv2.destroyAllWindows()
    print("\nSession ended.")


if __name__ == "__main__":
    main()
