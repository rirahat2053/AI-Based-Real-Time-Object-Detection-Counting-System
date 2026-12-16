"""Drawing helpers: boxes, labels, counting line and a stats panel."""

from __future__ import annotations

import colorsys
import hashlib
from typing import Dict, Iterable, Sequence, Tuple

import cv2
import numpy as np

from .line_counter import CountingLine, ObjectCounter
from .types import Detection

_color_cache: Dict[str, Tuple[int, int, int]] = {}


def class_color(name: str) -> Tuple[int, int, int]:
    """Stable, bright BGR color for each class name."""
    if name not in _color_cache:
        hue = int(hashlib.md5(name.encode()).hexdigest()[:6], 16) / 0xFFFFFF
        r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 1.0)
        _color_cache[name] = (int(b * 255), int(g * 255), int(r * 255))
    return _color_cache[name]


def _label(img: np.ndarray, text: str, org: Tuple[int, int], color, scale=0.5) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + base - 2), color, -1)
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 1, cv2.LINE_AA)


def draw_detections(img: np.ndarray, detections: Iterable[Detection]) -> None:
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = class_color(d.class_name)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        tid = f"#{d.track_id} " if d.track_id is not None else ""
        _label(img, f"{tid}{d.class_name} {d.confidence:.2f}", (x1, y1), color)
        cx, cy = (int(v) for v in d.center)
        cv2.circle(img, (cx, cy), 3, color, -1)


def draw_line(img: np.ndarray, line: CountingLine, flash: bool = False) -> None:
    p1, p2 = line.int_points
    color = (0, 255, 255) if flash else (255, 0, 255)
    cv2.line(img, p1, p2, color, 3, cv2.LINE_AA)


def draw_panel(img: np.ndarray, counter: ObjectCounter, fps: float | None = None) -> None:
    lines = [
        f"Unique objects: {counter.total_unique}",
        f"IN: {counter.total_in}   OUT: {counter.total_out}",
    ]
    if fps:
        lines.append(f"FPS: {fps:.1f}")
    for name, n in counter.current_counts.most_common(6):
        lines.append(f"{name}: {n} in frame")

    pad, lh = 8, 22
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for t in lines) + 2 * pad
    h = lh * len(lines) + pad
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (10 + w, 10 + h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (10 + pad, 10 + lh * (i + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)


def annotate(
    frame: np.ndarray,
    detections: Sequence[Detection],
    counter: ObjectCounter,
    fps: float | None = None,
    flash_line: bool = False,
) -> np.ndarray:
    img = frame.copy()
    if counter.line is not None:
        draw_line(img, counter.line, flash=flash_line)
    draw_detections(img, detections)
    draw_panel(img, counter, fps)
    return img
