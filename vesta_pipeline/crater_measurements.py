"""Crater instance mask extraction and pixel-space morphological characterization."""

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _fit_ellipse_safe(
    mask_u8: np.ndarray, area_px: int
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """
    Fit an ellipse to the largest external contour of a binary mask.

    Returns (major_axis_px, minor_axis_px, eccentricity, orientation_deg),
    or (None, None, None, None) if the mask is too small or degenerate.
    """
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, None, None, None

    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 5 or area_px < 5:
        return None, None, None, None

    try:
        (_, _), (axis_1, axis_2), angle = cv2.fitEllipse(largest)
        if not (np.isfinite(axis_1) and np.isfinite(axis_2)):
            return None, None, None, None
        major_axis = float(max(axis_1, axis_2))
        minor_axis = float(min(axis_1, axis_2))
        if major_axis <= 0.0 or minor_axis <= 0.0:
            return None, None, None, None
        ratio = min(1.0, minor_axis / major_axis)
        eccentricity = float(math.sqrt(max(0.0, 1.0 - ratio * ratio)))
        return major_axis, minor_axis, eccentricity, float(angle)
    except cv2.error:
        return None, None, None, None


def compute_mask_perimeter(mask_u8: np.ndarray) -> Optional[float]:
    """Compute total external boundary perimeter in pixels from the binary mask."""
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    perimeter = sum(float(cv2.arcLength(c, closed=True)) for c in contours)
    return perimeter if perimeter > 0.0 else None


def extract_crater_measurements(
    image_name: str,
    result: Any,
    orig_h: int,
    orig_w: int,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray]]:
    """
    Extract per-crater segmentation masks and pixel-space geometric measurements.

    All spatial measurements are strictly in pixel units. Invalid or degenerate
    ellipse/circularity values are recorded as None (NaN in CSV, null in JSON).
    """
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return [], []

    raw_masks = result.masks.data.detach().cpu().numpy()
    boxes_xyxy = result.boxes.xyxy.detach().cpu().numpy()
    confs = result.boxes.conf.detach().cpu().numpy()

    measurements: List[Dict[str, Any]] = []
    binary_masks: List[np.ndarray] = []

    for idx in range(len(boxes_xyxy)):
        crater_id = idx + 1
        conf = float(confs[idx])
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[idx]]
        bbox_w = max(0.0, x2 - x1)
        bbox_h = max(0.0, y2 - y1)

        raw_m = raw_masks[idx].astype(np.float32)
        if raw_m.shape != (orig_h, orig_w):
            raw_m = cv2.resize(raw_m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        mask_bool = raw_m > 0.5
        mask_u8 = mask_bool.astype(np.uint8)
        binary_masks.append(mask_bool)

        area_px = int(mask_bool.sum())
        if area_px > 0:
            eq_diam_px = float(2.0 * math.sqrt(area_px / math.pi))
            ys, xs = np.nonzero(mask_bool)
            centroid_x = float(xs.mean())
            centroid_y = float(ys.mean())
        else:
            eq_diam_px = None
            centroid_x = None
            centroid_y = None

        perimeter_px = compute_mask_perimeter(mask_u8) if area_px > 0 else None
        if area_px > 0 and perimeter_px is not None and perimeter_px > 0.0:
            circularity = float((4.0 * math.pi * area_px) / (perimeter_px ** 2))
            circularity = min(1.0, max(0.0, circularity))
        else:
            circularity = None

        major_px, minor_px, eccentricity, angle_deg = _fit_ellipse_safe(mask_u8, area_px)

        measurements.append({
            "image_name": image_name,
            "crater_id": crater_id,
            "confidence": round(conf, 4),
            "area_px2": area_px,
            "equivalent_diameter_px": round(eq_diam_px, 4) if eq_diam_px is not None else np.nan,
            "major_axis_px": round(major_px, 4) if major_px is not None else np.nan,
            "minor_axis_px": round(minor_px, 4) if minor_px is not None else np.nan,
            "eccentricity": round(eccentricity, 4) if eccentricity is not None else np.nan,
            "circularity": round(circularity, 4) if circularity is not None else np.nan,
            "perimeter_px": round(perimeter_px, 4) if perimeter_px is not None else np.nan,
            "centroid_x_px": round(centroid_x, 4) if centroid_x is not None else np.nan,
            "centroid_y_px": round(centroid_y, 4) if centroid_y is not None else np.nan,
            "bbox_width_px": round(bbox_w, 4),
            "bbox_height_px": round(bbox_h, 4),
            "bbox_x1_px": round(x1, 2),
            "bbox_y1_px": round(y1, 2),
            "bbox_x2_px": round(x2, 2),
            "bbox_y2_px": round(y2, 2),
            "ellipse_angle_deg": round(angle_deg, 2) if angle_deg is not None else np.nan,
            "unit_basis": "pixels",
        })

    return measurements, binary_masks
