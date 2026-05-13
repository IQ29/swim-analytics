class PoolCalibration:
    """Convert pixel distances to real-world meters."""

    def __init__(self):
        self._ppm = None  # pixels per meter

    def set_reference(self, pixel_distance: float, real_meters: float):
        """Set calibration using known distance (e.g. pool length)."""
        if real_meters <= 0:
            raise ValueError("real_meters must be positive")
        self._ppm = pixel_distance / real_meters

    def pixels_to_meters(self, pixels: float) -> float:
        """Convert pixel distance to meters."""
        if self._ppm is None:
            raise ValueError("Calibration not set. Call set_reference() first.")
        return pixels / self._ppm

    @property
    def is_calibrated(self) -> bool:
        return self._ppm is not None
