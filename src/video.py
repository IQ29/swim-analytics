import cv2
import numpy as np
from pathlib import Path
from typing import Iterator, Tuple, Dict


class VideoLoader:
    """Load a video file and iterate over frames with timestamps."""

    def __init__(self, path: str):
        if not Path(path).exists():
            raise FileNotFoundError(f"Video file not found: {path}")
        self.path = path
        self._metadata = None

    @property
    def metadata(self) -> Dict:
        """Return video metadata: fps, width, height, frame_count."""
        if self._metadata is None:
            cap = cv2.VideoCapture(self.path)
            self._metadata = {
                "fps": cap.get(cv2.CAP_PROP_FPS),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            }
            cap.release()
        return self._metadata

    def frames(self) -> Iterator[Tuple[np.ndarray, float]]:
        """Yield (frame, timestamp_seconds) for each frame in the video."""
        cap = cv2.VideoCapture(self.path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            timestamp = frame_idx / fps
            yield frame, timestamp
            frame_idx += 1
        cap.release()
