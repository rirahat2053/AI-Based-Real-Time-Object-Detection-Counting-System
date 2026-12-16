"""Glue: detector -> counter -> annotated frame."""

from __future__ import annotations

import time
from typing import List, Optional, Protocol, Tuple

import numpy as np

from .config import DEFAULT_LINE_POSITION
from .drawing import annotate
from .line_counter import CountingLine, CrossingEvent, ObjectCounter
from .types import Detection


class Detector(Protocol):
    def update(self, frame: np.ndarray) -> List[Detection]: ...


class FrameProcessor:
    """Processes frames one by one and keeps all counting state."""

    def __init__(
        self,
        detector: Detector,
        line_position: Optional[float] = DEFAULT_LINE_POSITION,
        orientation: str = "horizontal",
        swap_direction: bool = False,
    ) -> None:
        self.detector = detector
        self.line_position = line_position
        self.orientation = orientation
        self.counter = ObjectCounter(swap_direction=swap_direction)
        self.frame_idx = 0
        self._last_time: Optional[float] = None
        self._fps_smooth: Optional[float] = None
        self._flash_until = -1

    def _ensure_line(self, frame: np.ndarray) -> None:
        if self.counter.line is None and self.line_position is not None:
            h, w = frame.shape[:2]
            self.counter.line = CountingLine.from_relative(
                self.line_position, self.orientation, w, h
            )

    def _tick_fps(self) -> Optional[float]:
        now = time.perf_counter()
        if self._last_time is not None:
            inst = 1.0 / max(now - self._last_time, 1e-6)
            self._fps_smooth = inst if self._fps_smooth is None else 0.9 * self._fps_smooth + 0.1 * inst
        self._last_time = now
        return self._fps_smooth

    def process(
        self, frame: np.ndarray, video_fps: float = 30.0
    ) -> Tuple[np.ndarray, List[Detection], List[CrossingEvent]]:
        self._ensure_line(frame)
        detections = self.detector.update(frame)
        events = self.counter.update(detections, self.frame_idx, video_fps)
        if events:
            self._flash_until = self.frame_idx + 5
        annotated = annotate(
            frame, detections, self.counter,
            fps=self._tick_fps(),
            flash_line=self.frame_idx <= self._flash_until,
        )
        self.frame_idx += 1
        return annotated, detections, events
