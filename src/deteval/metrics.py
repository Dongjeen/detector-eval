"""Average Precision (AP), the standard object-detection score, written out.

For one class:
1. Sort every detection of that class, over all images, from most to least confident.
2. Walk down the list. A detection is a true positive (TP) if it overlaps a not-yet-matched
   ground-truth box of that class with IoU >= the threshold, else a false positive (FP).
   Each ground-truth box can be matched once, so a duplicate detection counts as FP.
3. After each detection: precision = TP / (TP + FP), recall = TP / number of ground-truth boxes.
4. AP is the area under that precision-recall curve. Following COCO, precision is first made
   non-increasing from the right and then sampled at 101 recall levels 0, 0.01, ..., 1.

AP50 uses IoU >= 0.5. AP50:95 (COCO's main number) averages AP over IoU 0.50, 0.55, ..., 0.95,
so it also rewards boxes that fit tightly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boxes import iou_matrix

COCO_IOUS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)


@dataclass
class Det:
    image: str
    box: np.ndarray  # xyxy pixels
    score: float
    label: str


@dataclass
class GT:
    image: str
    box: np.ndarray  # xyxy pixels
    label: str


@dataclass
class PRCurve:
    precision: np.ndarray
    recall: np.ndarray
    scores: np.ndarray
    n_gt: int


def match(dets: list[Det], gts: list[GT], iou_thr: float) -> tuple[np.ndarray, list[float]]:
    """Greedy COCO-style matching for one class.

    Returns (is_tp per detection, in descending score order) and the IoU of each TP.
    """
    order = sorted(range(len(dets)), key=lambda i: -dets[i].score)
    gt_by_image: dict[str, list[int]] = {}
    for j, g in enumerate(gts):
        gt_by_image.setdefault(g.image, []).append(j)
    used = np.zeros(len(gts), dtype=bool)
    tp = np.zeros(len(order), dtype=bool)
    tp_ious = []
    for rank, i in enumerate(order):
        d = dets[i]
        candidates = gt_by_image.get(d.image, [])
        if not candidates:
            continue
        ious = iou_matrix(d.box, np.stack([gts[j].box for j in candidates]))[0]
        best, best_iou = None, iou_thr
        for j, iou in zip(candidates, ious):
            if not used[j] and iou >= best_iou:  # the free ground-truth box it overlaps most
                best, best_iou = j, iou
        if best is not None:
            used[best] = True
            tp[rank] = True
            tp_ious.append(float(best_iou))
    return tp, tp_ious


def pr_curve(dets: list[Det], gts: list[GT], iou_thr: float = 0.5) -> PRCurve:
    tp, _ = match(dets, gts, iou_thr)
    scores = np.sort(np.array([d.score for d in dets]))[::-1]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    precision = ctp / np.maximum(ctp + cfp, 1)
    recall = ctp / max(len(gts), 1)
    return PRCurve(precision, recall, scores, len(gts))


def average_precision(curve: PRCurve) -> float:
    """COCO 101-point interpolated AP."""
    if curve.n_gt == 0 or len(curve.recall) == 0:
        return 0.0
    # make precision non-increasing: at each recall, the best precision achievable at that recall or more
    p = np.maximum.accumulate(curve.precision[::-1])[::-1]
    idx = np.searchsorted(curve.recall, RECALL_POINTS, side="left")
    sampled = np.where(idx < len(p), p[np.minimum(idx, len(p) - 1)], 0.0)
    return float(sampled.mean())


def ap(dets: list[Det], gts: list[GT], iou_thr: float = 0.5) -> float:
    return average_precision(pr_curve(dets, gts, iou_thr))


def ap_50_95(dets: list[Det], gts: list[GT]) -> float:
    return float(np.mean([ap(dets, gts, t) for t in COCO_IOUS]))


def best_iou_per_gt(dets: list[Det], gts: list[GT], min_score: float = 0.0) -> np.ndarray:
    """For each ground-truth box, the highest IoU of any same-class detection above min_score."""
    out = np.zeros(len(gts))
    for j, g in enumerate(gts):
        boxes = [d.box for d in dets if d.image == g.image and d.score >= min_score]
        if boxes:
            out[j] = iou_matrix(g.box, np.stack(boxes)).max()
    return out
