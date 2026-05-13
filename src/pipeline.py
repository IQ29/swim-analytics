import numpy as np
from typing import Dict, List, Tuple, Optional
from .video import VideoLoader
from .pose import PoseDetector
from .tracker import SwimmerTracker
from .calibration import PoolCalibration
from .speed import SpeedCalculator
from .stroke import StrokeAnalyzer
from .analysis import FormAnalyzer


class SwimPipeline:
    '''End-to-end swimming video analysis pipeline.'''

    def __init__(self, video_path: str, pool_length_meters: float = 25.0,
                 smooth_window: int = 5):
        self.loader = VideoLoader(video_path)
        self.detector = PoseDetector()
        self.tracker = SwimmerTracker()
        self.calibration = PoolCalibration()
        self.stroke = StrokeAnalyzer()
        self.form = FormAnalyzer()
        self.smooth_window = smooth_window

        # Default calibration: assume full video width = pool length
        # This gets refined when user calibrates in dashboard
        self.calibration.set_reference(
            pixel_distance=self.loader.metadata["width"],
            real_meters=pool_length_meters
        )
        self.speed_calc = SpeedCalculator(
            self.calibration,
            fps=self.loader.metadata["fps"],
            smooth_window=smooth_window
        )

        self.results: Dict = {
            "speeds": [],
            "stroke_rate": 0.0,
            "stroke_count": 0,
            "feedback": [],
            "fps": self.loader.metadata["fps"],
            "frame_count": self.loader.metadata["frame_count"],
        }

    def _centroid(self, landmarks: Dict) -> Optional[Tuple[float, float]]:
        if landmarks.get("nose", (0, 0, 0))[2] > 0.5:
            return (landmarks["nose"][0], landmarks["nose"][1])
        hips = [landmarks.get(k) for k in ("left_hip", "right_hip")
                if landmarks.get(k, (0, 0, 0))[2] > 0.5]
        if hips:
            return (np.mean([h[0] for h in hips]), np.mean([h[1] for h in hips]))
        return None

    def run(self) -> Dict:
        prev_centroid = None
        prev_time = None

        for frame, timestamp in self.loader.frames():
            landmarks = self.detector.detect(frame)

            if landmarks:
                self.tracker.update(landmarks)
                self.stroke.update(landmarks, timestamp)

                centroid = self._centroid(landmarks)
                if centroid and prev_centroid:
                    speed = self.speed_calc.compute(
                        prev_centroid, centroid, prev_time, timestamp
                    )
                    self.results["speeds"].append((timestamp, speed))

                feedback = self.form.analyze_frame(landmarks)
                if feedback:
                    self.results["feedback"].append((timestamp, feedback))

                prev_centroid = centroid
                prev_time = timestamp

        self.results["stroke_rate"] = self.stroke.stroke_rate
        self.results["stroke_count"] = self.stroke.left_arm_stroke_count

        self.detector.close()
        return self.results
