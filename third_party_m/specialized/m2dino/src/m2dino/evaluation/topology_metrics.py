"""Boundary-oriented metrics used in the revision experiments.

The paper reports Boundary-Region Accuracy (BR-Acc), Trimap IoU and class IoU
for thin objects.  ``boundary_f1`` and ``fragmentation_metrics`` are retained
only as legacy/reference utilities and are not the metrics reported as BF1 or
Fragmentation Rate in the revised manuscript.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def _disk(radius: int):
    if radius <= 0:
        return np.ones((1, 1), dtype=bool)
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y) <= radius * radius


def binary_boundary(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask ^ eroded


def boundary_f1(pred_mask: np.ndarray, gt_mask: np.ndarray, tolerance: int = 2) -> float:
    pred_b = binary_boundary(pred_mask)
    gt_b = binary_boundary(gt_mask)
    pred_n = int(pred_b.sum())
    gt_n = int(gt_b.sum())
    if pred_n == 0 and gt_n == 0:
        return 1.0
    if pred_n == 0 or gt_n == 0:
        return 0.0

    structure = _disk(tolerance)
    pred_match = pred_b & ndimage.binary_dilation(gt_b, structure=structure)
    gt_match = gt_b & ndimage.binary_dilation(pred_b, structure=structure)
    precision = pred_match.sum() / pred_n
    recall = gt_match.sum() / gt_n
    return float(2 * precision * recall / (precision + recall + 1e-12))


def semantic_boundary_f1(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    tolerance: int = 2,
    ignore_classes=(),
):
    per_class = {}
    values = []
    ignored = set(ignore_classes)
    for cls in range(num_classes):
        if cls in ignored:
            continue
        if not np.any(gt == cls) and not np.any(pred == cls):
            continue
        value = boundary_f1(pred == cls, gt == cls, tolerance=tolerance)
        per_class[cls] = value
        values.append(value)
    return float(np.mean(values)) if values else float("nan"), per_class


def _semantic_boundary_map(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    boundary = np.zeros_like(labels, dtype=bool)
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    boundary[:-1, :] |= labels[:-1, :] != labels[1:, :]
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return boundary


def boundary_region_accuracy(
    pred: np.ndarray,
    gt: np.ndarray,
    width: int = 2,
    ignore_classes=(),
    ignore_index: int = 255,
) -> float:
    """Semantic accuracy inside a GT-defined boundary band.

    This is the finalized BR-Acc protocol used by the revised paper.  It is
    deliberately not called BF1 because it does not perform contour-point
    matching and does not compute boundary precision/recall.
    """
    correct, count = boundary_region_counts(
        pred,
        gt,
        width=width,
        ignore_classes=ignore_classes,
        ignore_index=ignore_index,
    )
    if count == 0:
        return float("nan")
    return float(correct / count)


def boundary_region_counts(
    pred: np.ndarray,
    gt: np.ndarray,
    width: int = 2,
    ignore_classes=(),
    ignore_index: int = 255,
):
    """Return ``(correct_pixels, valid_boundary_pixels)`` for global accumulation."""
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    valid_source = gt != ignore_index

    # Do not create artificial transitions against ignored pixels.
    boundary = np.zeros_like(gt, dtype=bool)
    pair = valid_source[1:, :] & valid_source[:-1, :]
    diff = (gt[1:, :] != gt[:-1, :]) & pair
    boundary[1:, :] |= diff
    boundary[:-1, :] |= diff
    pair = valid_source[:, 1:] & valid_source[:, :-1]
    diff = (gt[:, 1:] != gt[:, :-1]) & pair
    boundary[:, 1:] |= diff
    boundary[:, :-1] |= diff

    band = ndimage.binary_dilation(boundary, structure=_disk(width))
    valid = band & valid_source
    for cls in ignore_classes:
        valid &= gt != cls

    count = int(valid.sum())
    correct = int((pred[valid] == gt[valid]).sum()) if count else 0
    return correct, count


def trimap_iou(pred, gt, num_classes: int, width: int = 3, ignore_classes=()):
    intersections, unions = trimap_intersection_union(
        pred,
        gt,
        num_classes=num_classes,
        width=width,
        ignore_classes=ignore_classes,
    )
    per_class = {}
    values = []
    for cls in range(num_classes):
        if cls in set(ignore_classes):
            continue
        union = unions[cls]
        if union == 0:
            continue
        iou = intersections[cls] / union
        per_class[cls] = float(iou)
        values.append(iou)
    return float(np.mean(values)) if values else float("nan"), per_class


def trimap_intersection_union(
    pred,
    gt,
    num_classes: int,
    width: int = 3,
    ignore_classes=(),
    ignore_index: int = 255,
):
    """Per-class trimap intersections/unions for dataset-level accumulation."""
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    valid = gt != ignore_index
    boundary = np.zeros_like(gt, dtype=bool)
    pair = valid[1:, :] & valid[:-1, :]
    diff = (gt[1:, :] != gt[:-1, :]) & pair
    boundary[1:, :] |= diff
    boundary[:-1, :] |= diff
    pair = valid[:, 1:] & valid[:, :-1]
    diff = (gt[:, 1:] != gt[:, :-1]) & pair
    boundary[:, 1:] |= diff
    boundary[:, :-1] |= diff
    band = ndimage.binary_dilation(boundary, structure=_disk(width)) & valid
    ignored = set(ignore_classes)
    intersections = np.zeros(num_classes, dtype=np.int64)
    unions = np.zeros(num_classes, dtype=np.int64)
    for cls in range(num_classes):
        if cls in ignored:
            continue
        pred_cls = (pred == cls) & band
        gt_cls = (gt == cls) & band
        intersections[cls] = np.logical_and(pred_cls, gt_cls).sum()
        unions[cls] = np.logical_or(pred_cls, gt_cls).sum()
    return intersections, unions


def class_iou(pred, gt, class_id: int) -> float:
    intersection, union = class_intersection_union(pred, gt, class_id)
    if union == 0:
        return float("nan")
    return float(intersection / union)


def class_intersection_union(pred, gt, class_id: int, ignore_index: int = 255):
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    valid = gt != ignore_index
    pred_cls = (pred == class_id) & valid
    gt_cls = (gt == class_id) & valid
    intersection = int(np.logical_and(pred_cls, gt_cls).sum())
    union = int(np.logical_or(pred_cls, gt_cls).sum())
    return intersection, union


def fragmentation_metrics(
    pred_road: np.ndarray,
    gt_road: np.ndarray,
    match_tolerance: int = 2,
    missing_as_fragment: bool = True,
):
    """Measure road fragmentation with explicit component accounting.

    For each GT connected component, count how many predicted connected
    components overlap its tolerance-dilated support. A matched component has
    score ``(k - 1) / k`` for ``k >= 1``; an unmatched GT component receives
    score 1 when ``missing_as_fragment`` is enabled. False-positive predicted
    components are reported separately instead of being hidden in FR.
    """
    structure = np.ones((3, 3), dtype=bool)
    gt_skeleton = skeletonize(np.asarray(gt_road, dtype=bool))
    pred_skeleton = skeletonize(np.asarray(pred_road, dtype=bool))
    gt_cc, n_gt = ndimage.label(gt_skeleton, structure=structure)
    pred_cc, n_pred = ndimage.label(pred_skeleton, structure=structure)

    scores = []
    matched_pred_ids = set()
    missed_gt = 0
    dilation_structure = _disk(match_tolerance)

    for gt_id in range(1, n_gt + 1):
        support = ndimage.binary_dilation(gt_cc == gt_id, structure=dilation_structure)
        pred_ids = set(np.unique(pred_cc[support]).tolist()) - {0}
        matched_pred_ids.update(pred_ids)
        k = len(pred_ids)
        if k == 0:
            missed_gt += 1
            if missing_as_fragment:
                scores.append(1.0)
        else:
            scores.append((k - 1) / k)

    false_positive_components = max(n_pred - len(matched_pred_ids), 0)
    return {
        "fragmentation_rate": float(np.mean(scores)) if scores else 0.0,
        "gt_components": int(n_gt),
        "pred_components": int(n_pred),
        "missed_gt_components": int(missed_gt),
        "missed_gt_component_rate": float(missed_gt / max(n_gt, 1)),
        "false_positive_components": int(false_positive_components),
        "false_positive_component_rate": float(false_positive_components / max(n_pred, 1)),
    }
