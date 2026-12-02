"""Image-based surface texture and crater morphology analysis module.

Note:
    All surface metrics computed here are derived strictly from 2D optical
    grayscale intensity and predicted crater masks. They represent image-based
    surface texture and crater morphology—not 3D terrain elevation, slope,
    geological composition, or DEM-derived surface roughness.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class BaseDEMTerrainAnalyzer(ABC):
    """Extension hook for future DEM-based 3D terrain analysis (slope, TPI, roughness)."""

    @abstractmethod
    def analyze_dem(self, dem_array: np.ndarray, pixel_scale_m: float) -> Dict[str, Any]:
        """Compute physical elevation, slope, and roughness metrics from a DEM raster."""
        raise NotImplementedError


def _compute_local_texture(gray_f32: np.ndarray, ksize: int = 7) -> np.ndarray:
    """Compute local neighborhood standard deviation using fast box filtering."""
    mean = cv2.boxFilter(gray_f32, ddepth=-1, ksize=(ksize, ksize), normalize=True)
    sq_mean = cv2.boxFilter(gray_f32 * gray_f32, ddepth=-1, ksize=(ksize, ksize), normalize=True)
    var = np.maximum(0.0, sq_mean - mean * mean)
    return np.sqrt(var)


def _compute_crater_density_map(
    height: int,
    width: int,
    binary_masks: List[np.ndarray],
    measurements: List[Dict[str, Any]],
) -> np.ndarray:
    """Build a smooth spatial density heatmap from predicted crater centroids/masks."""
    density = np.zeros((height, width), dtype=np.float32)
    if not binary_masks:
        return density

    for m, rec in zip(binary_masks, measurements):
        cx = rec.get("centroid_x_px")
        cy = rec.get("centroid_y_px")
        if cx is not None and cy is not None and np.isfinite(cx) and np.isfinite(cy):
            ix = min(width - 1, max(0, int(round(cx))))
            iy = min(height - 1, max(0, int(round(cy))))
            density[iy, ix] += 1.0
        else:
            density[m] += 1.0

    sigma = max(12.0, min(height, width) * 0.06)
    k = int(sigma * 6) | 1
    density = cv2.GaussianBlur(density, (k, k), sigmaX=sigma, sigmaY=sigma)
    return density


def analyze_surface_morphology(
    image_bgr: np.ndarray,
    image_name: str,
    measurements: List[Dict[str, Any]],
    binary_masks: List[np.ndarray],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """
    Compute image-level intensity, texture, edge density, and crater coverage statistics.

    Returns:
        summary: Dictionary of scalar image-level morphology statistics.
        maps: Dictionary of 2D arrays ('gray', 'edges', 'texture', 'density') for plotting.
    """
    h, w = image_bgr.shape[:2]
    total_pixels = float(h * w)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray_f32 = gray.astype(np.float32)

    mean_intensity = float(np.mean(gray_f32))
    std_intensity = float(np.std(gray_f32))
    min_val = float(np.min(gray_f32))
    max_val = float(np.max(gray_f32))
    michelson_contrast = (
        float((max_val - min_val) / (max_val + min_val))
        if (max_val + min_val) > 0.0
        else 0.0
    )

    local_tex = _compute_local_texture(gray_f32, ksize=7)
    local_texture_mean = float(np.mean(local_tex))
    local_texture_std = float(np.std(local_tex))

    edges = cv2.Canny(gray, threshold1=50, threshold2=150)
    edge_density = float(np.count_nonzero(edges)) / total_pixels if total_pixels > 0 else 0.0

    # Crater area and coverage (union prevents double-counting overlapping masks)
    if binary_masks:
        union_mask = np.zeros((h, w), dtype=bool)
        for m in binary_masks:
            union_mask |= m
        total_crater_area_union = int(union_mask.sum())
        total_crater_area_sum = int(sum(r["area_px2"] for r in measurements))
        crater_coverage_pct = (total_crater_area_union / total_pixels) * 100.0
    else:
        total_crater_area_union = 0
        total_crater_area_sum = 0
        crater_coverage_pct = 0.0

    num_craters = len(measurements)
    crater_density_per_mpix = (num_craters / total_pixels) * 1_000_000.0 if total_pixels > 0 else 0.0

    diams = [
        float(r["equivalent_diameter_px"])
        for r in measurements
        if r["equivalent_diameter_px"] is not None and np.isfinite(r["equivalent_diameter_px"])
    ]
    small_cnt = sum(1 for d in diams if d < 30.0)
    med_cnt = sum(1 for d in diams if 30.0 <= d < 80.0)
    large_cnt = sum(1 for d in diams if d >= 80.0)

    density_map = _compute_crater_density_map(h, w, binary_masks, measurements)

    summary = {
        "image_name": image_name,
        "width_px": w,
        "height_px": h,
        "crater_count": num_craters,
        "mean_intensity": round(mean_intensity, 3),
        "std_intensity": round(std_intensity, 3),
        "michelson_contrast": round(michelson_contrast, 4),
        "local_texture_mean": round(local_texture_mean, 3),
        "local_texture_std": round(local_texture_std, 3),
        "edge_density": round(edge_density, 5),
        "crater_density_per_mpix": round(crater_density_per_mpix, 2),
        "total_crater_area_union_px2": total_crater_area_union,
        "total_crater_area_sum_px2": total_crater_area_sum,
        "crater_coverage_pct": round(crater_coverage_pct, 3),
        "small_craters_lt_30px": small_cnt,
        "medium_craters_30_to_80px": med_cnt,
        "large_craters_ge_80px": large_cnt,
        "min_diameter_px": round(min(diams), 2) if diams else np.nan,
        "median_diameter_px": round(float(np.median(diams)), 2) if diams else np.nan,
        "mean_diameter_px": round(float(np.mean(diams)), 2) if diams else np.nan,
        "max_diameter_px": round(max(diams), 2) if diams else np.nan,
        "analysis_type": "image_based_2d_morphology_not_dem",
    }

    maps = {
        "gray": gray,
        "edges": edges,
        "texture": local_tex,
        "density": density_map,
    }
    return summary, maps
