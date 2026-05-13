import numpy as np
from collections import deque
from typing import Dict, Tuple, Optional


class StrokeAnalyzer:
    '''Detect arm strokes from joint angle oscillations.

    In swimming, the arm angle (shoulder-elbow-wrist) oscillates:
      - Extended arm (recovery/entry): angle near 0 degrees (straight line)
      - Bent arm (pull phase): larger angle
    We detect strokes by counting when the angle crosses a midpoint threshold.
    '''

    def __init__(self, min_angle: float = 15.0, max_angle: float = 80.0,
                 min_peak_distance: float = 0.3):
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.min_peak_distance = min_peak_distance
        self._angle_history = deque(maxlen=300)
        self._time_history = deque(maxlen=300)
        self._last_peak_time = None
        self._stroke_count = 0
        self._start_time = None
        self._last_time = 0.0

    def _compute_arm_angle(self, landmarks: Dict) -> Optional[float]:
        '''Compute shoulder-elbow-wrist angle for left arm.
        Returns angle in degrees (0 = straight, 180 = fully bent backward).'''
        shoulder = landmarks.get("left_shoulder")
        elbow = landmarks.get("left_elbow")
        wrist = landmarks.get("left_wrist")

        if not all([shoulder, elbow, wrist]):
            return None
        if min(shoulder[2], elbow[2], wrist[2]) < 0.5:
            return None

        # Vector from elbow to shoulder (upward)
        se = np.array([shoulder[0] - elbow[0], shoulder[1] - elbow[1]])
        # Vector from elbow to wrist
        ew = np.array([wrist[0] - elbow[0], wrist[1] - elbow[1]])

        se_norm = np.linalg.norm(se)
        ew_norm = np.linalg.norm(ew)
        if se_norm < 0.001 or ew_norm < 0.001:
            return None

        cos_angle = np.dot(se, ew) / (se_norm * ew_norm)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angle)))

    def update(self, landmarks: Dict, timestamp: float):
        angle = self._compute_arm_angle(landmarks)
        if angle is None:
            return

        self._angle_history.append(angle)
        self._time_history.append(timestamp)
        if self._start_time is None:
            self._start_time = timestamp
        self._last_time = timestamp

        if len(self._angle_history) < 3:
            return

        # Detect stroke: angle crosses above midpoint threshold
        # (arm transitions from extended to bent = stroke catch)
        midpoint = (self.min_angle + self.max_angle) / 2
        prev = self._angle_history[-2]
        curr = self._angle_history[-1]

        if prev < midpoint <= curr:
            if self._last_peak_time is None or                (timestamp - self._last_peak_time) > self.min_peak_distance:
                self._last_peak_time = timestamp
                self._stroke_count += 1

    @property
    def left_arm_stroke_count(self) -> int:
        return self._stroke_count

    @property
    def stroke_rate(self) -> float:
        '''Strokes per minute.'''
        if self._start_time is None or self._stroke_count == 0:
            return 0.0
        elapsed = self._last_time - self._start_time
        if elapsed <= 0:
            return 0.0
        return (self._stroke_count / elapsed) * 60.0
