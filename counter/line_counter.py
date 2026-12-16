"""Unique-object counting and line-crossing (IN / OUT) logic.

This module is pure Python, so it is easy to unit-test without a camera or model.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .types import Detection

Point = Tuple[float, float]


@dataclass
class CountingLine:
    """A line segment from ``p1`` to ``p2``.

    An object whose center moves from the negative side to the positive side
    is counted as **IN**; the opposite movement is **OUT**.
    For lines built with :meth:`from_relative`, IN means moving *down*
    (horizontal line) or moving *right* (vertical line).
    """

    p1: Point
    p2: Point

    @classmethod
    def from_relative(
        cls, position: float, orientation: str, width: int, height: int
    ) -> "CountingLine":
        if not 0.0 <= position <= 1.0:
            raise ValueError("position must be between 0 and 1")
        if orientation == "horizontal":
            y = position * height
            return cls((0.0, y), (float(width), y))
        if orientation == "vertical":
            x = position * width
            return cls((x, float(height)), (x, 0.0))
        raise ValueError("orientation must be 'horizontal' or 'vertical'")

    def side(self, point: Point) -> int:
        """-1, 0 or +1 depending on which side of the line ``point`` lies."""
        (x1, y1), (x2, y2) = self.p1, self.p2
        px, py = point
        cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if abs(cross) < 1e-9:
            return 0
        return 1 if cross > 0 else -1

    def within_segment(self, point: Point, margin: float = 0.0) -> bool:
        """True if the point projects onto the segment (not past its ends)."""
        (x1, y1), (x2, y2) = self.p1, self.p2
        dx, dy = x2 - x1, y2 - y1
        length_sq = dx * dx + dy * dy
        if length_sq == 0:
            return False
        t = ((point[0] - x1) * dx + (point[1] - y1) * dy) / length_sq
        return -margin <= t <= 1.0 + margin

    @property
    def int_points(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return (
            (int(round(self.p1[0])), int(round(self.p1[1]))),
            (int(round(self.p2[0])), int(round(self.p2[1]))),
        )


@dataclass
class CrossingEvent:
    frame: int
    time_sec: float
    track_id: int
    class_name: str
    direction: str  # "IN" or "OUT"


@dataclass
class ObjectCounter:
    """Keeps unique-object counts and IN/OUT counts across frames."""

    line: Optional[CountingLine] = None
    swap_direction: bool = False

    track_class: Dict[int, str] = field(default_factory=dict)
    first_seen: Dict[int, int] = field(default_factory=dict)
    _last_side: Dict[int, int] = field(default_factory=dict)
    _counted_in: set = field(default_factory=set)
    _counted_out: set = field(default_factory=set)
    in_counts: Counter = field(default_factory=Counter)
    out_counts: Counter = field(default_factory=Counter)
    current_counts: Counter = field(default_factory=Counter)
    events: List[CrossingEvent] = field(default_factory=list)
    frames_processed: int = 0

    def update(
        self, detections: Sequence[Detection], frame_idx: int, fps: float = 30.0
    ) -> List[CrossingEvent]:
        """Feed one frame of detections; returns new crossing events."""
        self.frames_processed += 1
        self.current_counts = Counter(d.class_name for d in detections)
        new_events: List[CrossingEvent] = []

        for det in detections:
            tid = det.track_id
            if tid is None:
                continue  # untracked boxes are shown but never counted

            if tid not in self.track_class:
                # The first class seen for a track is kept, so a flickering
                # label cannot make one object count as two classes.
                self.track_class[tid] = det.class_name
                self.first_seen[tid] = frame_idx

            if self.line is None:
                continue

            center = det.center
            side = self.line.side(center)
            prev = self._last_side.get(tid)

            if (
                prev is not None
                and side != 0
                and side != prev
                and self.line.within_segment(center, margin=0.05)
            ):
                direction = "IN" if prev < side else "OUT"
                if self.swap_direction:
                    direction = "OUT" if direction == "IN" else "IN"
                event = self._register(tid, direction, frame_idx, fps)
                if event:
                    new_events.append(event)

            if side != 0:
                self._last_side[tid] = side

        return new_events

    def _register(
        self, tid: int, direction: str, frame_idx: int, fps: float
    ) -> Optional[CrossingEvent]:
        done = self._counted_in if direction == "IN" else self._counted_out
        if tid in done:
            return None  # each object is counted at most once per direction
        done.add(tid)
        name = self.track_class[tid]
        (self.in_counts if direction == "IN" else self.out_counts)[name] += 1
        event = CrossingEvent(
            frame=frame_idx,
            time_sec=round(frame_idx / fps, 2) if fps else 0.0,
            track_id=tid,
            class_name=name,
            direction=direction,
        )
        self.events.append(event)
        return event

    # ---- summaries -------------------------------------------------------
    @property
    def unique_counts(self) -> Counter:
        return Counter(self.track_class.values())

    @property
    def total_unique(self) -> int:
        return len(self.track_class)

    @property
    def total_in(self) -> int:
        return sum(self.in_counts.values())

    @property
    def total_out(self) -> int:
        return sum(self.out_counts.values())

    def summary_rows(self) -> List[dict]:
        classes = sorted(
            set(self.unique_counts) | set(self.in_counts) | set(self.out_counts),
            key=lambda c: (-self.unique_counts[c], c),
        )
        return [
            {
                "class": c,
                "unique_objects": self.unique_counts[c],
                "in": self.in_counts[c],
                "out": self.out_counts[c],
            }
            for c in classes
        ]

    def reset(self) -> None:
        line, swap = self.line, self.swap_direction
        self.__init__(line=line, swap_direction=swap)
