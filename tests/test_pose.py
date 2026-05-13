import numpy as np
import pytest
from src.pose import PoseDetector


def test_creates_detector():
    detector = PoseDetector()
    assert detector is not None


def test_detect_returns_none_on_empty_frame():
    detector = PoseDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = detector.detect(frame)
    # Empty frame may or may not detect — just verify no crash
    assert result is None or isinstance(result, dict)


def test_detector_is_reusable():
    detector = PoseDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(3):
        result = detector.detect(frame)
        assert result is None or isinstance(result, dict)


def test_landmark_keys_match_swimming_relevance():
    detector = PoseDetector()
    expected_keys = [
        "nose", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist",
        "left_hip", "right_hip", "left_knee", "right_knee",
        "left_ankle", "right_ankle",
    ]
    for key in expected_keys:
        assert key in PoseDetector.LANDMARK_NAMES.values()


def test_close_cleans_up():
    detector = PoseDetector()
    detector.close()
    # Should not crash on double close
    detector.close()
