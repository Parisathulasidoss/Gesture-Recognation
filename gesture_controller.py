from abc import ABC, abstractmethod
import numpy as np

from face_mode import FaceGestureMode
from hand_mode import HandGestureMode


class GestureMode(ABC):
    @abstractmethod
    def reset(self):
        pass

    @abstractmethod
    def process(self, bgr_frame) -> tuple[np.ndarray, dict]:
        """
        Process a single BGR frame.
        Returns: (annotated_frame, status_dict)
        status_dict keys:
            'face_detected' or 'hand_detected': bool
            'action': str or None
            'metrics': dict
            'cursor': (x, y)
        """
        pass


class GestureController:
    def __init__(self):
        self.face_mode = FaceGestureMode()
        self.hand_mode = HandGestureMode()
        self.current_mode = "face"

    def switch_mode(self):
        if self.current_mode == "face":
            self.current_mode = "hand"
            self.hand_mode.reset()
        else:
            self.current_mode = "face"
            self.face_mode.reset()

    def process(self, frame) -> tuple[np.ndarray, dict]:
        if self.current_mode == "face":
            return self.face_mode.process(frame)
        else:
            return self.hand_mode.process(frame)

    def calibrate(self):
        if self.current_mode == "face":
            self.face_mode.request_recalibrate()
