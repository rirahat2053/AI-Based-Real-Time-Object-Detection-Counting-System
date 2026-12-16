import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from counter import CountingLine, Detection, FrameProcessor, ObjectCounter  # noqa: E402


def det(tid, cx, cy, name="person", size=20):
    return Detection((cx - size, cy - size, cx + size, cy + size), 0, name, 0.9, tid)


def run(counter, track):
    """track: list of per-frame detection lists"""
    for i, dets in enumerate(track):
        counter.update(dets, i, fps=10)


# ---------------------------------------------------------------- line geometry
def test_horizontal_line_sides():
    line = CountingLine.from_relative(0.5, "horizontal", 640, 480)
    assert line.side((100, 100)) == -1   # above
    assert line.side((100, 400)) == 1    # below
    assert line.side((100, 240)) == 0    # on the line


def test_vertical_line_sides():
    line = CountingLine.from_relative(0.5, "vertical", 640, 480)
    assert line.side((100, 100)) == -1   # left
    assert line.side((600, 100)) == 1    # right


def test_bad_arguments():
    with pytest.raises(ValueError):
        CountingLine.from_relative(1.5, "horizontal", 10, 10)
    with pytest.raises(ValueError):
        CountingLine.from_relative(0.5, "diagonal", 10, 10)


# ---------------------------------------------------------------- counting
def test_moving_down_counts_in_once():
    c = ObjectCounter(line=CountingLine.from_relative(0.5, "horizontal", 640, 480))
    run(c, [[det(1, 300, y)] for y in range(100, 400, 20)])
    assert c.total_in == 1 and c.total_out == 0
    assert c.events[0].direction == "IN" and c.events[0].track_id == 1


def test_moving_up_counts_out():
    c = ObjectCounter(line=CountingLine.from_relative(0.5, "horizontal", 640, 480))
    run(c, [[det(7, 300, y, "car")] for y in range(400, 100, -20)])
    assert c.total_out == 1 and c.out_counts["car"] == 1


def test_jitter_on_line_is_not_double_counted():
    c = ObjectCounter(line=CountingLine.from_relative(0.5, "horizontal", 640, 480))
    ys = [200, 230, 250, 235, 245, 236, 260, 300]   # wobbles around y=240
    run(c, [[det(1, 300, y)] for y in ys])
    assert c.total_in == 1
    assert c.total_out == 1  # it really did go back up once
    run(c, [[det(1, 300, y)] for y in [230, 250, 230, 250]])
    assert (c.total_in, c.total_out) == (1, 1)  # never more than once per direction


def test_vertical_line_right_is_in():
    c = ObjectCounter(line=CountingLine.from_relative(0.5, "vertical", 640, 480))
    run(c, [[det(3, x, 200)] for x in range(100, 600, 50)])
    assert c.total_in == 1


def test_swap_direction():
    c = ObjectCounter(line=CountingLine.from_relative(0.5, "horizontal", 640, 480),
                      swap_direction=True)
    run(c, [[det(1, 300, y)] for y in range(100, 400, 20)])
    assert c.total_out == 1 and c.total_in == 0


def test_crossing_outside_segment_is_ignored():
    c = ObjectCounter(line=CountingLine((0, 240), (200, 240)))  # short line on the left
    run(c, [[det(1, 500, y)] for y in range(100, 400, 20)])
    assert c.total_in == 0


def test_unique_counts_and_class_flicker():
    c = ObjectCounter()
    frames = [
        [det(1, 10, 10, "car"), det(2, 50, 50, "person")],
        [det(1, 12, 10, "truck"), det(2, 52, 50, "person")],  # car flickers to truck
        [det(1, 14, 10, "car"), det(3, 90, 90, "person")],
    ]
    run(c, frames)
    assert c.total_unique == 3
    assert c.unique_counts == {"car": 1, "person": 2}


def test_untracked_detections_are_not_counted():
    c = ObjectCounter(line=CountingLine.from_relative(0.5, "horizontal", 640, 480))
    run(c, [[det(None, 300, y)] for y in range(100, 400, 20)])
    assert c.total_unique == 0 and c.total_in == 0
    assert c.current_counts["person"] == 1  # still visible in the live count


def test_summary_rows_and_reset():
    c = ObjectCounter(line=CountingLine.from_relative(0.5, "horizontal", 640, 480))
    run(c, [[det(1, 300, y), det(2, 100, 500 - y, "bus")] for y in range(100, 400, 20)])
    rows = {r["class"]: r for r in c.summary_rows()}
    assert rows["person"]["in"] == 1 and rows["bus"]["out"] == 1
    c.reset()
    assert c.total_unique == 0 and c.line is not None


# ---------------------------------------------------------------- end to end
class FakeDetector:
    """Stands in for YOLO: three objects moving through the frame."""

    def __init__(self):
        self.t = 0

    def update(self, frame):
        t = self.t
        self.t += 1
        out = [det(1, 100, 40 + 8 * t, "person", 15),          # walks down  -> IN
               det(2, 300, 440 - 8 * t, "car", 25)]            # drives up   -> OUT
        if t > 10:
            out.append(det(3, 500, 60 + 8 * (t - 10), "dog", 12))  # appears later -> IN
        return out


def make_video(path, n=55, w=640, h=480):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for i in range(n):
        vw.write(np.full((h, w, 3), (40 + i, 60, 80), np.uint8))
    vw.release()


def test_frame_processor_annotates():
    p = FrameProcessor(FakeDetector())
    frame = np.zeros((480, 640, 3), np.uint8)
    annotated, dets, _ = p.process(frame)
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0          # boxes, line and panel were drawn
    assert frame.sum() == 0             # input frame left untouched
    assert len(dets) == 2


def test_cli_end_to_end(tmp_path):
    import count_video

    video = tmp_path / "in.mp4"
    make_video(video)
    out = tmp_path / "out.mp4"
    rc = count_video.main(
        ["--source", str(video), "--output", str(out), "--report-dir", str(tmp_path / "r")],
        detector=FakeDetector(),
    )
    assert rc == 0
    assert out.exists() and cv2.VideoCapture(str(out)).get(cv2.CAP_PROP_FRAME_COUNT) == 55

    summary = pd.read_csv(next((tmp_path / "r").glob("summary_*.csv")))
    total = summary[summary["class"] == "TOTAL"].iloc[0]
    assert (total.unique_objects, total["in"], total.out) == (3, 2, 1)

    events = pd.read_csv(next((tmp_path / "r").glob("events_*.csv")))
    assert sorted(events.direction) == ["IN", "IN", "OUT"]
