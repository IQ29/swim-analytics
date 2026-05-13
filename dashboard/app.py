'''Swim Video Analytics Dashboard'''
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import tempfile
import os
import os
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "0")
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import SwimPipeline

st.set_page_config(page_title="Swim Analytics", layout="wide")
st.title("Swim Video Analytics")

# --- Sidebar ---
with st.sidebar:
    st.header("Upload & Settings")
    video_file = st.file_uploader("Upload swimming video", type=["mp4", "mov", "avi", "mkv"])
    pool_length = st.selectbox("Pool length", [25, 50], index=0)
    st.divider()
    st.caption("Upload a video to analyze speed, stroke rate, and form.")

# --- Main ---
if video_file is None:
    st.info("Upload a swimming video to get started.")
    st.markdown("""
    ### What this does
    - **Instantaneous speed** -- m/s over time
    - **Stroke rate** -- strokes per minute
    - **Form feedback** -- improvement suggestions from body position

    ### Tips
    - Film from the side of the pool, perpendicular to the swimmer
    - Keep the camera steady (tripod recommended)
    - Include lane markings for better calibration
    """)
else:
    # Save uploaded video to temp
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_file.read())
        tmp_path = tmp.name

    with st.spinner("Analyzing video..."):
        pipeline = SwimPipeline(tmp_path, pool_length_meters=pool_length)
        results = pipeline.run()

    os.unlink(tmp_path)

    # --- Metrics Row ---
    col1, col2, col3, col4 = st.columns(4)

    speeds = [s for _, s in results["speeds"]]
    avg_speed = sum(speeds) / len(speeds) if speeds else 0
    max_speed = max(speeds) if speeds else 0

    col1.metric("Avg Speed", f"{avg_speed:.2f} m/s")
    col2.metric("Max Speed", f"{max_speed:.2f} m/s")
    col3.metric("Stroke Rate", f"{results['stroke_rate']:.1f} spm")
    col4.metric("Strokes", str(results["stroke_count"]))

    # --- Speed Chart ---
    st.subheader("Speed Over Time")
    if speeds:
        times = [t for t, _ in results["speeds"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=times, y=speeds,
            mode="lines",
            name="Speed (m/s)",
            line=dict(color="#1f77b4", width=2),
            fill="tozeroy",
            fillcolor="rgba(31, 119, 180, 0.1)",
        ))
        fig.update_layout(
            xaxis_title="Time (seconds)",
            yaxis_title="Speed (m/s)",
            height=350,
            margin=dict(l=20, r=20, t=10, b=20),
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

    # --- Feedback ---
    st.subheader("Improvement Suggestions")
    if results["feedback"]:
        feedback_df = pd.DataFrame([
            {"Time": f"{t:.1f}s", "Suggestion": ", ".join(fb)}
            for t, fb in results["feedback"]
        ])
        st.dataframe(feedback_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No form issues detected in this video.")

    st.caption(f"Processed {results['frame_count']} frames at {results['fps']} FPS")
