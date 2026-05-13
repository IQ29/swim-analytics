import numpy as np
from src.stroke import StrokeAnalyzer


def test_detects_stroke_cycle():
    analyzer = StrokeAnalyzer(min_angle=15, max_angle=80, min_peak_distance=0.1)

    # Simulate arm cycling: extended (small angle) -> bent (large angle) -> extended
    # shoulder at (0.3, 0.4), elbow at (0.3, 0.55) -- upper arm vertical down
    for i in range(100):
        t = i * 0.05
        phase = t * 6.28  # 1 Hz cycle
        # target angle oscillates: 5 (extended) to 70 (bent)
        target_angle = 37.5 + 32.5 * np.sin(phase)
        angle_rad = target_angle * np.pi / 180

        # Place wrist so that shoulder-elbow-wrist angle = target_angle
        # upper arm length = 0.15, forearm length = 0.15
        upper_dir = np.array([0.0, 1.0])  # elbow to shoulder = up
        # Forearm direction: rotate from upper_dir by angle_rad
        forearm_dir = np.array([
            np.sin(angle_rad),
            np.cos(angle_rad),
        ])
        wrist_pos = np.array([0.3, 0.55]) - 0.15 * forearm_dir  # elbow to wrist

        landmarks = {
            "left_shoulder": (0.3, 0.4, 1.0),
            "left_elbow": (0.3, 0.55, 1.0),
            "left_wrist": (float(wrist_pos[0]), float(wrist_pos[1]), 1.0),
        }
        analyzer.update(landmarks, timestamp=t)

    assert analyzer.left_arm_stroke_count >= 3


def test_returns_zero_with_no_data():
    analyzer = StrokeAnalyzer()
    assert analyzer.stroke_rate == 0.0


def test_stroke_rate_in_range():
    analyzer = StrokeAnalyzer(min_angle=15, max_angle=80, min_peak_distance=0.1)

    for i in range(600):  # 30 sec at 20 fps
        t = i * 0.05
        # 48 strokes/min = 0.8 Hz
        phase = t * 0.8 * 6.28
        target_angle = 37.5 + 32.5 * np.sin(phase)
        angle_rad = target_angle * np.pi / 180

        forearm_dir = np.array([np.sin(angle_rad), np.cos(angle_rad)])
        wrist_pos = np.array([0.3, 0.55]) - 0.15 * forearm_dir

        landmarks = {
            "left_shoulder": (0.3, 0.4, 1.0),
            "left_elbow": (0.3, 0.55, 1.0),
            "left_wrist": (float(wrist_pos[0]), float(wrist_pos[1]), 1.0),
        }
        analyzer.update(landmarks, timestamp=t)

    rate = analyzer.stroke_rate
    # 0.8 Hz = 48 spm, allow 40-60
    assert 40 < rate < 60, f"Expected 40-60 spm, got {rate:.1f}"


def test_detects_stroke_cycle_original():
    '''Original test - simple oscillation test.'''
    analyzer = StrokeAnalyzer(min_angle=15, max_angle=80, min_peak_distance=0.1)

    for i in range(100):
        t = i * 0.05
        phase = t * 6.28
        target_angle = 37.5 + 32.5 * np.sin(phase)
        angle_rad = target_angle * np.pi / 180
        forearm_dir = np.array([np.sin(angle_rad), np.cos(angle_rad)])
        wrist_pos = np.array([0.3, 0.55]) - 0.15 * forearm_dir

        landmarks = {
            "left_shoulder": (0.3, 0.4, 1.0),
            "left_elbow": (0.35, 0.5, 1.0),
            "left_wrist": (float(wrist_pos[0]), float(wrist_pos[1]), 1.0),
        }
        analyzer.update(landmarks, timestamp=t)

    assert analyzer.left_arm_stroke_count >= 3
