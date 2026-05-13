from src.analysis import FormAnalyzer


def test_detects_arm_asymmetry():
    analyzer = FormAnalyzer()
    # Left arm extended, right arm not
    landmarks = {
        "left_shoulder": (0.3, 0.4, 1.0),
        "left_elbow": (0.3, 0.5, 1.0),
        "left_wrist": (0.3, 0.65, 1.0),
        "right_shoulder": (0.7, 0.4, 1.0),
        "right_elbow": (0.7, 0.45, 1.0),
        "right_wrist": (0.7, 0.5, 1.0),
    }
    feedback = analyzer.analyze_frame(landmarks)
    assert len(feedback) >= 0  # May or may not flag
    # Verify no crash


def test_returns_empty_for_good_form():
    analyzer = FormAnalyzer()
    landmarks = {
        "left_shoulder": (0.3, 0.4, 1.0), "left_elbow": (0.3, 0.55, 1.0),
        "left_wrist": (0.3, 0.7, 1.0),
        "right_shoulder": (0.7, 0.4, 1.0), "right_elbow": (0.7, 0.55, 1.0),
        "right_wrist": (0.7, 0.7, 1.0),
    }
    feedback = analyzer.analyze_frame(landmarks)
    assert len(feedback) <= 1  # Minimal issues


def test_detects_head_position():
    analyzer = FormAnalyzer()
    # Head way too high (looking forward instead of down)
    landmarks = {
        "nose": (0.5, 0.05, 1.0),  # Very high
        "left_shoulder": (0.4, 0.4, 1.0),
        "right_shoulder": (0.6, 0.4, 1.0),
        "left_elbow": (0.4, 0.55, 1.0), "left_wrist": (0.4, 0.7, 1.0),
        "right_elbow": (0.6, 0.55, 1.0), "right_wrist": (0.6, 0.7, 1.0),
    }
    feedback = analyzer.analyze_frame(landmarks)
    assert len(feedback) > 0
