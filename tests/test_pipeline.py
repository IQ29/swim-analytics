from src.pipeline import SwimPipeline


def test_pipeline_runs_on_test_video(tmp_path):
    import cv2, numpy as np
    video_path = str(tmp_path / "swim.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(video_path, fourcc, 30, (640, 480))
    for _ in range(10):
        writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    writer.release()

    pipeline = SwimPipeline(video_path, pool_length_meters=25)
    results = pipeline.run()

    assert "speeds" in results
    assert "stroke_rate" in results
    assert "stroke_count" in results
    assert "feedback" in results
    assert isinstance(results["stroke_rate"], float)
