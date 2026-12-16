"""Streamlit dashboard for real-time object detection and counting.

Run:  streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from counter.config import DEFAULT_CLASSES, DEFAULT_CONFIDENCE, DEFAULT_LINE_POSITION
from counter.pipeline import FrameProcessor
from counter.report import events_dataframe, summary_dataframe

EXTRA_CLASSES = ["traffic light", "backpack", "handbag", "laptop", "cell phone", "umbrella"]
MAX_WIDTH = 1280  # large frames are resized for speed

st.set_page_config(page_title="AI Object Counter", page_icon="🎯", layout="wide")

# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
source = st.sidebar.radio("Video source", ["📹 Live webcam", "🎞️ Upload video (MP4)"])
cam_index = 0
uploaded = None
if source.startswith("📹"):
    cam_index = st.sidebar.number_input("Camera index", min_value=0, max_value=10, value=0)
else:
    uploaded = st.sidebar.file_uploader("Upload a short video", type=["mp4", "avi", "mov", "mkv"])

st.sidebar.subheader("Model")
model_name = st.sidebar.selectbox(
    "YOLO weights", ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt"],
    help="'n' is fastest, 's' is more accurate. Weights download automatically on first use.",
)
confidence = st.sidebar.slider("Confidence threshold", 0.1, 0.9, DEFAULT_CONFIDENCE, 0.05)
classes = st.sidebar.multiselect(
    "Objects to detect", DEFAULT_CLASSES + EXTRA_CLASSES, default=DEFAULT_CLASSES
)

st.sidebar.subheader("Counting line")
use_line = st.sidebar.checkbox("Enable IN / OUT counting", value=True)
orientation = st.sidebar.radio("Orientation", ["horizontal", "vertical"], horizontal=True)
line_pos = st.sidebar.slider("Line position", 0.05, 0.95, DEFAULT_LINE_POSITION, 0.05)
swap = st.sidebar.checkbox("Swap IN / OUT direction")
st.sidebar.caption("IN = moving down (horizontal line) or right (vertical line).")

# ---------------------------------------------------------------- header
st.title("🎯 AI-Based Real-Time Object Detection & Counting")
st.caption("YOLO + ByteTrack + OpenCV · unique-ID tracking · line-crossing IN/OUT counts · CSV export")

c1, c2, _ = st.columns([1, 1, 4])
start = c1.button("▶️ Start", type="primary", use_container_width=True)
stop = c2.button("⏹️ Stop", use_container_width=True)

if "running" not in st.session_state:
    st.session_state.running = False


def release_capture() -> None:
    cap = st.session_state.pop("cap", None)
    if cap is not None:
        cap.release()


if stop:
    st.session_state.running = False
    release_capture()

video_col, stats_col = st.columns([3, 2])
frame_slot = video_col.empty()
progress_slot = video_col.empty()
with stats_col:
    m1, m2, m3 = st.columns(3)
    total_slot, in_slot, out_slot = m1.empty(), m2.empty(), m3.empty()
    st.markdown("**Class-wise counts**")
    table_slot = st.empty()
    chart_slot = st.empty()


def render_stats(processor: FrameProcessor) -> None:
    counter = processor.counter
    total_slot.metric("Unique objects", counter.total_unique)
    in_slot.metric("IN ⬇️", counter.total_in)
    out_slot.metric("OUT ⬆️", counter.total_out)
    df = pd.DataFrame(counter.summary_rows(), columns=["class", "unique_objects", "in", "out"])
    table_slot.dataframe(df, hide_index=True, use_container_width=True)
    if not df.empty:
        chart_slot.bar_chart(df.set_index("class")[["unique_objects", "in", "out"]])


def open_capture():
    if uploaded is not None:
        suffix = Path(uploaded.name).suffix or ".mp4"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(uploaded.getbuffer())
        tmp.close()
        return cv2.VideoCapture(tmp.name), True
    return cv2.VideoCapture(int(cam_index)), False


if start:
    if not classes:
        st.error("Select at least one object class.")
    elif source.startswith("🎞️") and uploaded is None:
        st.error("Please upload a video first.")
    else:
        from counter.detector import YoloTracker

        release_capture()
        with st.spinner("Loading YOLO model..."):
            detector = YoloTracker(model_name, classes=classes, confidence=confidence)
        st.session_state.processor = FrameProcessor(
            detector, line_pos if use_line else None, orientation, swap
        )
        st.session_state.running = True

# ---------------------------------------------------------------- main loop
if st.session_state.running:
    processor: FrameProcessor = st.session_state.processor
    # The capture lives in session state, so touching a widget mid-run
    # continues the same video instead of restarting it (no double counting).
    if "cap" not in st.session_state:
        st.session_state.cap, st.session_state.is_file = open_capture()
    cap, is_file = st.session_state.cap, st.session_state.is_file
    if not cap.isOpened():
        st.session_state.running = False
        release_capture()
        st.error("Could not open the video source. Check the camera index or the file.")
    else:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
        finished = False
        while st.session_state.running:
            ok, frame = cap.read()
            if not ok:
                finished = True
                break
                h, w = frame.shape[:2]
                if w > MAX_WIDTH:
                    frame = cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)))

            annotated, _, _ = processor.process(frame, fps)
            st.session_state.last_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_slot.image(st.session_state.last_frame, channels="RGB",
                             use_container_width=True)

            if processor.frame_idx % 5 == 0:
                render_stats(processor)
                if total_frames:
                    progress_slot.progress(min(processor.frame_idx / total_frames, 1.0),
                                           text=f"Frame {processor.frame_idx}/{total_frames}")
        if finished:
            st.session_state.running = False
            release_capture()
            st.success("Finished ✅  Download the reports below.")

# ---------------------------------------------------------------- results
if "processor" in st.session_state:
    processor = st.session_state.processor
    if "last_frame" in st.session_state:
        frame_slot.image(st.session_state.last_frame, channels="RGB", use_container_width=True)
    render_stats(processor)

    st.divider()
    st.subheader("📄 Reports")
    summary_df = summary_dataframe(processor.counter)
    events_df = events_dataframe(processor.counter)

    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download summary CSV", summary_df.to_csv(index=False),
                       "object_count_summary.csv", "text/csv", use_container_width=True)
    d2.download_button("⬇️ Download crossing events CSV", events_df.to_csv(index=False),
                       "object_crossing_events.csv", "text/csv", use_container_width=True)

    with st.expander(f"Crossing event log ({len(events_df)} events)"):
        st.dataframe(events_df, hide_index=True, use_container_width=True)
else:
    frame_slot.info("Choose a source in the sidebar and press **▶️ Start**.")
