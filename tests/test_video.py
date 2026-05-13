import numpy as np
import cv2
import pytest
from src.video import VideoLoader


def _create_test_video(path, num_frames=5, fps=30, size=(640, 480)):
    """Helper to create a minimal test video file."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, fps, size)
    for i in range(num_frames):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        frame[:, :, 0] = i * 50  # Varying blue channel per frame
        writer.write(frame)
    writer.release()


def test_loads_video_and_yields_frames(tmp_path):
    video_path = str(tmp_path / "test.mp4")
    _create_test_video(video_path, num_frames=5)

    loader = VideoLoader(video_path)
    frames = list(loader.frames())

    assert len(frames) == 5
    for frame, ts in frames:
        assert isinstance(frame, np.ndarray)
        assert isinstance(ts, float)
    assert frames[0][1] == 0.0
    assert frames[4][1] > 0.0


def test_raises_on_missing_file():
    with pytest.raises(FileNotFoundError):
        VideoLoader("nonexistent.mp4")


def test_reports_video_metadata(tmp_path):
    video_path = str(tmp_path / "test.mp4")
    _create_test_video(video_path, num_frames=10, fps=30, size=(640, 480))

    loader = VideoLoader(video_path)
    meta = loader.metadata

    assert meta["fps"] == 30.0
    assert meta["width"] == 640
    assert meta["height"] == 480
    assert meta["frame_count"] == 10
