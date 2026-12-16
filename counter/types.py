"""Shared data types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Detection:
    """One detected object in one frame."""

    box: Tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    class_id: int
    class_name: str
    confidence: float
    track_id: Optional[int] = None  # unique ID assigned by the tracker

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
