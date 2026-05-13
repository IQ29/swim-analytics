import numpy as np
from src.calibration import PoolCalibration
from src.speed import SpeedCalculator


def test_calculates_speed():
    cal = PoolCalibration()
    cal.set_reference(pixel_distance=500, real_meters=25.0)
    calc = SpeedCalculator(cal, fps=30.0, smooth_window=1)

    # 1.33 px/frame at 30fps with 500px=25m => ~2 m/s
    speed = calc.compute((100, 200), (101.33, 200), 0.0, 1/30)
    assert abs(speed - 2.0) < 0.15


def test_returns_zero_for_stationary():
    cal = PoolCalibration()
    cal.set_reference(pixel_distance=500, real_meters=25.0)
    calc = SpeedCalculator(cal, fps=30.0)
    speed = calc.compute((100, 200), (100, 200), 0.0, 1/30)
    assert speed == 0.0


def test_smoothing_reduces_noise():
    cal = PoolCalibration()
    cal.set_reference(pixel_distance=500, real_meters=25.0)
    calc = SpeedCalculator(cal, fps=30.0, smooth_window=5)

    speeds = []
    for i in range(20):
        noise = np.random.randn() * 0.5
        speed = calc.compute(
            (100 + i * 1.33, 200),
            (100 + (i+1) * 1.33 + noise, 200),
            i/30, (i+1)/30
        )
        speeds.append(speed)

    # After smoothing, speeds shouldn't jump wildly
    assert max(speeds) - min(speeds) < 2.0
