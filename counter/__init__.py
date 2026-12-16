"""AI-based real-time object detection, tracking and counting."""

from .config import DEFAULT_CLASSES
from .line_counter import CountingLine, ObjectCounter
from .pipeline import FrameProcessor
from .types import Detection

__all__ = [
    "DEFAULT_CLASSES",
    "CountingLine",
    "Detection",
    "FrameProcessor",
    "ObjectCounter",
]
