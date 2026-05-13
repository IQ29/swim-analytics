# Swim Video Analytics — Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** Build a tool that analyzes phone-recorded swimming videos and outputs a dashboard with instantaneous speed, stroke rate, and improvement suggestions for coaches and parents.

**Architecture:** Python pipeline — frame extraction (OpenCV) → pose estimation (MediaPipe) → swimmer tracking → speed/stroke calculation → Streamlit dashboard. All CPU-only, no GPU required.

**Tech Stack:** Python 3.11, MediaPipe Pose, OpenCV, numpy, scipy, Streamlit, Plotly, pytest

**Users:** Swimming coaches (primary), swimmer parents (secondary)

---

## Phase 0: Project Scaffold

### Task 0.1: Create project structure and venv

**Files:**
- Create: `swim-analytics/pyproject.toml`
- Create: `swim-analytics/requirements.txt`
- Create: `swim-analytics/src/__init__.py`
- Create: `swim-analytics/tests/__init__.py`

**Step 1: Create directories**
```bash
mkdir -p ~/Documents/swim-analytics/{src,tests,dashboard/components,docs/plans,data}
```

**Step 2: Install dependencies (use Python 3.11 venv)**
```bash
cd ~/Documents/swim-analytics
/usr/local/bin/python3.11 -m venv venv
source venv/bin/activate
pip install mediapipe opencv-python numpy scipy streamlit plotly pandas pytest pytest-cov
```

**Step 3: Commit**
```bash
cd ~/Documents/swim-analytics && git init && git add -A && git commit -m "chore: project scaffold"
```

---

## Phase 1: Video Ingestion

### Task 1.1: Frame extractor — VideoLoader class

**Objective:** Load video, yield frames with timestamps, expose metadata (fps, width, height, frame_count).

**Files:** `src/video.py`, `tests/test_video.py`

**Core API:**
```python
loader = VideoLoader("swim.mp4")
print(loader.metadata)  # {"fps": 30, "width": 1920, ...}
for frame, timestamp in loader.frames():
    process(frame)  # timestamp in seconds
```

**Tests:**
- Loads test video and yields correct number of frames
- Raises FileNotFoundError for missing files
- Metadata reports correct fps, resolution, frame count

---

## Phase 2: Pose Estimation

### Task 2.1: PoseDetector — MediaPipe Pose wrapper

**Objective:** Detect swimmer body landmarks per frame.

**Files:** `src/pose.py`, `tests/test_pose.py`

**Landmarks tracked:** nose, left/right shoulder, elbow, wrist, hip, knee, ankle (13 key points)

**Core API:**
```python
detector = PoseDetector()
landmarks = detector.detect(frame)
# Returns {"nose": (0.5, 0.3, 0.98), "left_shoulder": (0.45, 0.4, 0.95), ...} or None
```

---

## Phase 3: Swimmer Tracking

### Task 3.1: SwimmerTracker — centroid-based tracking

**Objective:** Match swimmer across frames by nearest-centroid.

**Files:** `src/tracker.py`, `tests/test_tracker.py`

**Core API:**
```python
tracker = SwimmerTracker(distance_threshold=200, max_lost_frames=30)
track_id = tracker.update(landmarks)  # Returns int or None
```

**Logic:** Compute centroid from nose or hip midpoint → match to nearest existing track → return consistent ID.

---

## Phase 4: Speed Calculation

### Task 4.1: PoolCalibration — pixel-to-meter conversion

**Objective:** Convert pixel distances to real-world meters.

**Files:** `src/calibration.py`, `tests/test_calibration.py`

```python
cal = PoolCalibration()
cal.set_reference(pixel_distance=500, real_meters=25.0)  # User marks pool length
meters = cal.pixels_to_meters(100)  # 5.0
```

### Task 4.2: SpeedCalculator — instantaneous speed

**Objective:** Frame-to-frame displacement → m/s with smoothing.

**Files:** `src/speed.py`, `tests/test_speed.py`

```python
calc = SpeedCalculator(calibration=cal, fps=30.0, smooth_window=5)
speed = calc.compute(prev_centroid, curr_centroid, prev_time, curr_time)
# Returns float m/s, smoothed over window
```

---

## Phase 5: Stroke Analysis

### Task 5.1: StrokeAnalyzer — arm stroke detection

**Objective:** Count strokes from arm angle oscillations, compute rate (strokes/min).

**Files:** `src/stroke.py`, `tests/test_stroke.py`

**Approach:** Track shoulder-elbow-wrist angle over time → peak detection → count cycles.

```python
analyzer = StrokeAnalyzer()
analyzer.update(landmarks, timestamp)
print(analyzer.stroke_rate)      # strokes/min
print(analyzer.stroke_count)     # total
```

---

## Phase 6: Analysis Engine

### Task 6.1: FormAnalyzer — improvement suggestions

**Objective:** Check symmetry, extension, body position → generate feedback.

**Files:** `src/analysis.py`, `tests/test_analysis.py`

**Checks:**
- Arm extension symmetry (left vs right reach)
- Body roll angle
- Head position (too high/low)
- Kick symmetry

```python
analyzer = FormAnalyzer()
feedback = analyzer.analyze_frame(landmarks)
# ["Right arm not fully extending — try reaching further forward"]
```

---

## Phase 7: Pipeline

### Task 7.1: SwimPipeline — end-to-end processing

**Objective:** Wire everything together — video in, structured results out.

**Files:** `src/pipeline.py`, `tests/test_pipeline.py`

```python
pipeline = SwimPipeline("swim.mp4", pool_length_meters=25)
results = pipeline.run()
# {"speeds": [(0.0, 1.8), (0.033, 1.9), ...],
#  "stroke_rate": 58.2,
#  "stroke_count": 42,
#  "feedback": [(5.0, ["Right arm short"]), ...]}
```

---

## Phase 8: Dashboard

### Task 8.1: Streamlit dashboard

**Objective:** Web UI — upload video, see metrics, share with coaches/parents.

**Files:** `dashboard/app.py`, `dashboard/components/metrics.py`, `dashboard/components/charts.py`

**Layout:**
1. Sidebar: file upload, pool length (25m/50m), calibrate button
2. Main panel: Plotly speed-over-time chart
3. Metric cards: avg speed, max speed, stroke rate, stroke count
4. Improvement suggestions list with timestamps

---

## Phase 9: Validation

### Task 9.1: Test with real swimming footage

Verify pose detection works on actual swimming video, speeds are realistic (~1.5-2.5 m/s), stroke rate matches manual count.

---

## Summary

| Phase | Tasks | Est. |
|-------|-------|------|
| 0: Scaffold | 1 | 5 min |
| 1: Video | 1 | 10 min |
| 2: Pose | 1 | 15 min |
| 3: Tracking | 1 | 15 min |
| 4: Speed | 2 | 20 min |
| 5: Stroke | 1 | 20 min |
| 6: Analysis | 1 | 15 min |
| 7: Pipeline | 1 | 15 min |
| 8: Dashboard | 1 | 30 min |
| 9: Validation | 1 | 15 min |
| **Total** | **11** | **~2.5 hrs** |
