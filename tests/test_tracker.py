import pytest
from src.tracker import SwimmerTracker


def test_tracks_single_swimmer():
    tracker = SwimmerTracker()
    id1 = tracker.update({"nose": (0.5, 0.3, 0.9)})
    id2 = tracker.update({"nose": (0.52, 0.32, 0.9)})
    assert id1 == id2  # Same swimmer


def test_returns_none_on_no_detection():
    tracker = SwimmerTracker()
    tracker.update({"nose": (0.5, 0.3, 0.9)})
    result = tracker.update(None)
    assert result is None


def test_assigns_new_id_for_distant_swimmer():
    tracker = SwimmerTracker(distance_threshold=0.1)
    id1 = tracker.update({"nose": (0.5, 0.3, 0.9)})
    id2 = tracker.update({"nose": (0.9, 0.8, 0.9)})  # Far away
    assert id1 != id2


def test_uses_hip_fallback_when_nose_invisible():
    tracker = SwimmerTracker()
    landmarks = {
        "left_hip": (0.4, 0.6, 1.0),
        "right_hip": (0.6, 0.6, 1.0),
    }
    track_id = tracker.update(landmarks)
    assert track_id is not None
