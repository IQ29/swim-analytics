import numpy as np
from typing import Optional, Dict, Tuple


class SwimmerTracker:
    """Centroid-based tracker matching swimmers across frames."""

    def __init__(self, distance_threshold: float = 0.3, max_lost_frames: int = 30):
        self.distance_threshold = distance_threshold
        self.max_lost_frames = max_lost_frames
        self.tracks = {}  # track_id -> {"centroid": (x,y), "lost": int}
        self.next_id = 0

    def _get_centroid(self, landmarks: Dict[str, Tuple]) -> Optional[Tuple[float, float]]:
        """Compute centroid from nose (preferred) or hip midpoint."""
        if landmarks.get("nose", (0, 0, 0))[2] > 0.5:
            return (landmarks["nose"][0], landmarks["nose"][1])
        hips = [landmarks.get(k) for k in ("left_hip", "right_hip")
                if landmarks.get(k, (0, 0, 0))[2] > 0.5]
        if hips:
            return (np.mean([h[0] for h in hips]), np.mean([h[1] for h in hips]))
        return None

    def update(self, landmarks: Optional[Dict]) -> Optional[int]:
        """Update tracker. Returns track_id or None."""
        if landmarks is None:
            for t in self.tracks.values():
                t["lost"] += 1
            self.tracks = {k: v for k, v in self.tracks.items() if v["lost"] <= self.max_lost_frames}
            return None

        centroid = self._get_centroid(landmarks)
        if centroid is None:
            return None

        # Find nearest active track
        best_id, best_dist = None, float("inf")
        for tid, track in self.tracks.items():
            if track["lost"] > 0:
                continue
            d = np.sqrt((centroid[0] - track["centroid"][0])**2 +
                        (centroid[1] - track["centroid"][1])**2)
            if d < best_dist and d < self.distance_threshold:
                best_dist, best_id = d, tid

        if best_id is not None:
            self.tracks[best_id] = {"centroid": centroid, "lost": 0}
            return best_id

        # New swimmer
        self.tracks[self.next_id] = {"centroid": centroid, "lost": 0}
        self.next_id += 1
        return self.next_id - 1
