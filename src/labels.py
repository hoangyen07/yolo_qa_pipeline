"""Parsing and validation for YOLO labels: `class cx cy width height` per line."""
import math
from dataclasses import dataclass

from src.matching import Box

NUM_CLASSES = 80
EDGE_TOLERANCE = 1e-3  # allows for rounding in the source labels


@dataclass(frozen=True)
class Annotation:
    """One labelled object. Box values are fractions of the image size."""

    class_id: int
    cx: float
    cy: float
    width: float
    height: float

    def to_xyxy(self, image_width: int, image_height: int) -> Box:
        """Convert to pixel coordinates (x1, y1, x2, y2)."""
        return (
            (self.cx - self.width / 2) * image_width,
            (self.cy - self.height / 2) * image_height,
            (self.cx + self.width / 2) * image_width,
            (self.cy + self.height / 2) * image_height,
        )


def parse_labels(text: str) -> list[Annotation]:
    """
    Parse the contents of a YOLO label file.

    Raises:
        ValueError: If any line is invalid.
    """
    errors = find_label_errors(text)
    if errors:
        raise ValueError("; ".join(errors))

    annotations = []
    for line in text.splitlines():
        class_id, *values = line.split()
        annotations.append(Annotation(int(class_id), *map(float, values)))
    return annotations


def find_label_errors(text: str) -> list[str]:
    """
    Find problems in the contents of a YOLO label file.

    Args:
        text: Label file contents. Empty text is valid: a background image.

    Returns:
        One message per problem, or an empty list if the labels are valid.
    """
    errors = []
    seen: set[str] = set()

    for number, line in enumerate(text.splitlines(), start=1):
        problem = _find_line_error(line)
        if problem is None and line in seen:
            problem = "duplicate label"
        if problem is not None:
            errors.append(f"line {number}: {problem}")
        seen.add(line)

    return errors


def _find_line_error(line: str) -> str | None:
    fields = line.split()
    if len(fields) != 5:
        return f"expected 5 values, got {len(fields)}"

    if not fields[0].isdecimal() or int(fields[0]) >= NUM_CLASSES:
        return f"class ID must be an integer from 0 to {NUM_CLASSES - 1}"

    try:
        cx, cy, width, height = map(float, fields[1:])
    except ValueError:
        return "box values must be numbers"

    if not all(math.isfinite(value) for value in (cx, cy, width, height)):
        return "box values must be finite"

    if width <= 0 or height <= 0:
        return "box width and height must be positive"

    edges = (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
    if min(edges) < -EDGE_TOLERANCE or max(edges) > 1 + EDGE_TOLERANCE:
        return "box is outside the image"

    return None
