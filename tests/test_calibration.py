import pytest
from src.calibration import PoolCalibration


def test_converts_pixels_to_meters():
    cal = PoolCalibration()
    cal.set_reference(pixel_distance=500, real_meters=25.0)
    assert cal.pixels_to_meters(100) == 5.0
    assert cal.pixels_to_meters(500) == 25.0


def test_raises_if_uncalibrated():
    cal = PoolCalibration()
    with pytest.raises(ValueError, match="Calibration not set"):
        cal.pixels_to_meters(100)


def test_calibration_from_lane_markers():
    cal = PoolCalibration()
    cal.set_reference(pixel_distance=300, real_meters=15.0)
    assert cal.pixels_to_meters(150) == 7.5
