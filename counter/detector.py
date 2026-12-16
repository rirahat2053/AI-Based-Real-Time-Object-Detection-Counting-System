"""YOLO detector + ByteTrack tracker wrapper."""

from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np

from .config import DEFAULT_CONFIDENCE, DEFAULT_IOU, DEFAULT_MODEL, DEFAULT_TRACKER
from .types import Detection


class YoloTracker:
    """Runs YOLO detection with built-in multi-object tracking.

    Every object keeps the same ``track_id`` across frames, so the same
    person or vehicle is never counted twice.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        classes: Optional[Iterable[str]] = None,
        confidence: float = DEFAULT_CONFIDENCE,
        iou: float = DEFAULT_IOU,
        tracker: str = DEFAULT_TRACKER,
        device: Optional[str] = None,
    ) -> None:
        from ultralytics import YOLO  # imported lazily so the rest of the package works without it

        self.model_path = model_path
        self.confidence = confidence
        self.iou = iou
        self.tracker = tracker
        self.device = device
        self._yolo_cls = YOLO
        self.model = YOLO(model_path)
        self.names = self.model.names  # {class_id: class_name}
        self.class_ids = self._resolve_class_ids(classes)

    def _resolve_class_ids(self, classes: Optional[Iterable[str]]) -> Optional[List[int]]:
        if not classes:
            return None
        wanted = {c.strip().lower() for c in classes}
        ids = [cid for cid, name in self.names.items() if name.lower() in wanted]
        unknown = wanted - {self.names[i].lower() for i in ids}
        if unknown:
            raise ValueError(f"Unknown class name(s) for this model: {sorted(unknown)}")
        return ids

    def update(self, frame: np.ndarray) -> List[Detection]:
        """Detect and track objects in one BGR frame."""
        results = self.model.track(
            frame,
            persist=True,
            conf=self.confidence,
            iou=self.iou,
            classes=self.class_ids,
            tracker=self.tracker,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(cls)

        return [
            Detection(
                box=tuple(float(v) for v in xyxy[i]),
                class_id=int(cls[i]),
                class_name=self.names[int(cls[i])],
                confidence=float(conf[i]),
                track_id=None if ids[i] is None else int(ids[i]),
            )
            for i in range(len(cls))
        ]

    def reset(self) -> None:
        """Start fresh tracking (e.g. before a new video)."""
        self.model = self._yolo_cls(self.model_path)
