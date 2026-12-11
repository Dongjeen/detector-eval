"""Box formats and Intersection over Union (IoU).

Two formats appear in this project:
- ltwh, normalised: [left, top, width, height] as fractions of the image (Custom Vision labels)
- xyxy, pixels: [x1, y1, x2, y2] corners (YOLO output, and what IoU is computed on)
"""

from __future__ import annotations

import numpy as np


def ltwh_norm_to_xyxy(box, width: int, height: int) -> np.ndarray:
    left, top, w, h = box
    return np.array([left * width, top * height, (left + w) * width, (top + h) * height], dtype=float)


def area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in a (N, 4) with every box in b (M, 4), as an (N, M) array.

    IoU = overlap area / (area a + area b - overlap area): 1 for identical boxes, 0 for disjoint.
    """
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    # corners of the overlap rectangle, broadcast to (N, M)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
