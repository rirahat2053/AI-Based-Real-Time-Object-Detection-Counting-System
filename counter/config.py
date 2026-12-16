"""Project-wide defaults."""

# COCO class names that the system detects by default.
DEFAULT_CLASSES = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
    "dog",
    "cat",
    "chair",
    "bottle",
]

DEFAULT_MODEL = "yolo11n.pt"   # downloaded automatically by Ultralytics on first run
DEFAULT_CONFIDENCE = 0.35
DEFAULT_IOU = 0.5
DEFAULT_TRACKER = "bytetrack.yaml"

# Counting line position as a fraction of frame height (horizontal) or width (vertical).
DEFAULT_LINE_POSITION = 0.5
