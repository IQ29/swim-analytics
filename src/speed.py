import numpy as np
from collections import deque
from typing import Tuple
from .calibration import PoolCalibration


class SpeedCalculator:
    """Calculate instantaneous swimming speed in m/s."""

    def __init__(self, calibration: PoolCalibration, fps: float, smooth_window: int = 5):
        self.calibration = calibration
        self.fps = fps
        self._history = deque(maxlen=smooth_window)

    def compute(self, prev_centroid: Tuple[float, float],
                curr_centroid: Tuple[float, float],
                prev_time: float, curr_time: float) -> float:
        """Compute speed in m/s between two frames."""
        px_dist = np.sqrt(
            (curr_centroid[0] - prev_centroid[0]) ** 2 +
            (curr_centroid[1] - prev_centroid[1]) ** 2
        )
        meters = self.calibration.pixels_to_meters(px_dist)
        dt = curr_time - prev_time
        if dt <= 0:
            return 0.0

        raw = meters / dt
        self._history.append(raw)
        return float(np.mean(self._history))
