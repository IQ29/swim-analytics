import mediapipe as mp
import numpy as np
from typing import Optional, Dict, Tuple


class PoseDetector:
    """MediaPipe Pose wrapper for swimming body landmark detection."""

    LANDMARK_NAMES = {
        0: "nose",
        11: "left_shoulder",
        12: "right_shoulder",
        13: "left_elbow",
        14: "right_elbow",
        15: "left_wrist",
        16: "right_wrist",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
        27: "left_ankle",
        28: "right_ankle",
    }

    def __init__(self, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame: np.ndarray) -> Optional[Dict[str, Tuple[float, float, float]]]:
        """Detect pose landmarks. Returns {name: (x, y, visibility)} or None."""
        if frame.shape[-1] == 3:
            rgb = np.ascontiguousarray(frame[..., ::-1])  # BGR to RGB
        else:
            rgb = frame

        results = self.pose.process(rgb)

        if not results.pose_landmarks:
            return None

        landmarks = {}
        for idx, name in self.LANDMARK_NAMES.items():
            lm = results.pose_landmarks.landmark[idx]
            landmarks[name] = (lm.x, lm.y, lm.visibility)

        return landmarks

    def close(self):
        """Release MediaPipe resources."""
        if hasattr(self, 'pose'):
            try:
                self.pose.close()
            except ValueError:
                pass  # Already closed
