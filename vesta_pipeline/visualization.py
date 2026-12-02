"""Visualization utilities for annotated craters, overlays, morphology maps, and charts."""

import os
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_PALETTE_BGR = [
    (60, 220, 60),
    (255, 160, 40),
    (60, 140, 255),
    (220, 80, 220),
    (40, 220, 220),
    (120, 255, 180),
]


def _draw_clean_crater(
    canvas: np.ndarray,
    rec: Dict[str, Any],
    mask_bool: np.ndarray,
    show_crater_ids: bool = False,
    show_confidence: bool = False,
) -> None:
    """Draw a clean green crater boundary and a small red centroid dot from an actual mask."""
    h, w = canvas.shape[:2]
    green = (0, 255, 0)
    red = (0, 0, 255)

    mask_u8 = mask_bool.astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return

    largest = max(contours, key=cv2.contourArea)
    circ = rec.get("circularity")
    drew_ellipse = False

    # Fit an ellipse only when the mask is sufficiently circular; otherwise preserve actual contour
    if circ is not None and np.isfinite(circ) and circ >= 0.88 and len(largest) >= 5:
        try:
            ellipse = cv2.fitEllipse(largest)
            (ecx, ecy), (ax1, ax2), _ = ellipse
            if np.isfinite(ecx) and np.isfinite(ecy) and ax1 > 0 and ax2 > 0:
                cv2.ellipse(canvas, ellipse, green, thickness=2, lineType=cv2.LINE_AA)
                drew_ellipse = True
        except cv2.error:
            drew_ellipse = False

    if not drew_ellipse:
        cv2.drawContours(canvas, contours, -1, green, thickness=2, lineType=cv2.LINE_AA)

    cx = rec.get("centroid_x_px")
    cy = rec.get("centroid_y_px")
    if cx is not None and cy is not None and np.isfinite(cx) and np.isfinite(cy):
        ix = int(round(cx))
        iy = int(round(cy))
        if 0 <= ix < w and 0 <= iy < h:
            cv2.circle(canvas, (ix, iy), radius=3, color=red, thickness=-1, lineType=cv2.LINE_AA)

    if show_crater_ids or show_confidence:
        parts = []
        if show_crater_ids:
            parts.append(f"#{rec['crater_id']}")
        if show_confidence:
            parts.append(f"{rec['confidence']:.2f}")
        label = " ".join(parts)
        lx = int(round(cx)) + 5 if cx is not None and np.isfinite(cx) else int(round(rec["bbox_x1_px"]))
        ly = int(round(cy)) - 5 if cy is not None and np.isfinite(cy) else int(round(rec["bbox_y1_px"]))
        lx = max(2, min(w - 60, lx))
        ly = max(12, min(h - 4, ly))
        cv2.putText(canvas, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.4, green, 1, cv2.LINE_AA)


def save_raw_masks(
    stem: str,
    binary_masks: List[np.ndarray],
    masks_dir: str,
) -> str:
    """Save individual binary instance masks and a combined instance-ID map for inspection."""
    os.makedirs(masks_dir, exist_ok=True)
    if not binary_masks:
        return ""
    h, w = binary_masks[0].shape[:2]
    id_map = np.zeros((h, w), dtype=np.uint16)
    for idx, mask_bool in enumerate(binary_masks, start=1):
        id_map[mask_bool] = idx
        mask_path = os.path.join(masks_dir, f"{stem}_crater_{idx:03d}_mask.png")
        cv2.imwrite(mask_path, (mask_bool.astype(np.uint8) * 255))
    id_map_path = os.path.join(masks_dir, f"{stem}_instance_id_map.png")
    cv2.imwrite(id_map_path, id_map)
    return id_map_path


def save_annotated_and_overlay_images(
    image_bgr: np.ndarray,
    stem: str,
    measurements: List[Dict[str, Any]],
    binary_masks: List[np.ndarray],
    annotated_dir: str,
    overlay_dir: str,
    save_overlay: bool = True,
    style: str = "clean",
    show_crater_ids: bool = False,
    show_confidence: bool = False,
    custom_annotated_filename: str = "",
) -> Tuple[str, str]:
    """
    Save dimension-preserving annotated image and optional transparent mask overlay.

    style='clean' (default): green crater boundaries and small red centroid dots.
    style='classic': multicoloured contours, bounding boxes, and text labels.
    """
    h, w = image_bgr.shape[:2]
    annotated = image_bgr.copy()
    overlay_base = image_bgr.copy()
    mask_tint = image_bgr.copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.35, min(0.55, w / 1200.0))

    for idx, (rec, mask_bool) in enumerate(zip(measurements, binary_masks)):
        color = _PALETTE_BGR[idx % len(_PALETTE_BGR)]
        mask_tint[mask_bool] = color

        if style == "clean":
            _draw_clean_crater(
                annotated,
                rec,
                mask_bool,
                show_crater_ids=show_crater_ids,
                show_confidence=show_confidence,
            )
        else:
            cid = rec["crater_id"]
            conf = rec["confidence"]
            mask_u8 = mask_bool.astype(np.uint8)
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(annotated, contours, -1, color, thickness=2)

            x1 = int(round(rec["bbox_x1_px"]))
            y1 = int(round(rec["bbox_y1_px"]))
            x2 = int(round(rec["bbox_x2_px"]))
            y2 = int(round(rec["bbox_y2_px"]))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (240, 240, 240), thickness=1)

            label = f"#{cid} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
            ly = max(th + 4, y1 - 2)
            lx = max(0, min(w - tw - 4, x1))
            cv2.rectangle(annotated, (lx, ly - th - 3), (lx + tw + 3, ly + 2), (20, 20, 20), -1)
            cv2.putText(annotated, label, (lx + 1, ly - 1), font, font_scale, color, 1, cv2.LINE_AA)

    out_name = custom_annotated_filename if custom_annotated_filename else f"{stem}_annotated.png"
    annotated_path = os.path.join(annotated_dir, out_name)
    cv2.imwrite(annotated_path, annotated)

    overlay_path = ""
    if save_overlay:
        alpha = 0.35
        blended = cv2.addWeighted(mask_tint, alpha, overlay_base, 1.0 - alpha, 0.0)
        for idx, mask_bool in enumerate(binary_masks):
            c = (0, 255, 0) if style == "clean" else _PALETTE_BGR[idx % len(_PALETTE_BGR)]
            contours, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(blended, contours, -1, c, thickness=1)
        overlay_path = os.path.join(overlay_dir, f"{stem}_overlay.png")
        cv2.imwrite(overlay_path, blended)

    return annotated_path, overlay_path


def save_morphology_maps(
    stem: str,
    maps: Dict[str, np.ndarray],
    morphology_dir: str,
) -> Dict[str, str]:
    """Save grayscale, crater density heatmap, intensity heatmap, and edge/texture maps."""
    paths: Dict[str, str] = {}

    # 1. Grayscale image
    gray_p = os.path.join(morphology_dir, f"{stem}_grayscale.png")
    cv2.imwrite(gray_p, maps["gray"])
    paths["grayscale"] = gray_p

    # 2. Crater density heatmap
    dens_p = os.path.join(morphology_dir, f"{stem}_crater_density.png")
    dens = maps["density"]
    d_max = float(np.max(dens))
    dens_norm = ((dens / d_max) * 255.0).astype(np.uint8) if d_max > 0 else np.zeros_like(dens, dtype=np.uint8)
    dens_color = cv2.applyColorMap(dens_norm, cv2.COLORMAP_INFERNO)
    cv2.imwrite(dens_p, dens_color)
    paths["crater_density"] = dens_p

    # 3. Image intensity heatmap
    int_p = os.path.join(morphology_dir, f"{stem}_intensity.png")
    int_color = cv2.applyColorMap(maps["gray"], cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(int_p, int_color)
    paths["intensity"] = int_p

    # 4. Edge / texture visualization
    edge_p = os.path.join(morphology_dir, f"{stem}_edges.png")
    tex = maps["texture"]
    t_max = float(np.max(tex))
    tex_norm = ((tex / t_max) * 255.0).astype(np.uint8) if t_max > 0 else np.zeros_like(tex, dtype=np.uint8)
    tex_color = cv2.applyColorMap(tex_norm, cv2.COLORMAP_OCEAN)
    # Overlay Canny edges in bright yellow
    tex_color[maps["edges"] > 0] = (0, 235, 255)
    cv2.imwrite(edge_p, tex_color)
    paths["edges"] = edge_p

    return paths


def save_summary_charts(
    all_measurements: List[Dict[str, Any]],
    charts_dir: str,
) -> Dict[str, str]:
    """Generate aggregate crater size and confidence distribution histograms."""
    chart_paths: Dict[str, str] = {}
    if not all_measurements:
        return chart_paths

    diams = [
        float(r["equivalent_diameter_px"])
        for r in all_measurements
        if r["equivalent_diameter_px"] is not None and np.isfinite(r["equivalent_diameter_px"])
    ]
    confs = [float(r["confidence"]) for r in all_measurements]

    if diams:
        fig, ax = plt.subplots(figsize=(8, 4.8), dpi=180)
        ax.hist(diams, bins=25, color="#2E6B9E", edgecolor="#1A252F", alpha=0.85)
        ax.axvline(float(np.median(diams)), color="#C0392B", linestyle="--", linewidth=1.6,
                   label=f"Median: {np.median(diams):.1f} px")
        ax.set_xlabel("Equivalent-Area Diameter (pixels)", fontsize=11)
        ax.set_ylabel("Predicted Crater Count", fontsize=11)
        ax.set_title("Vesta Predicted Crater Size Distribution (Pixel Units)", fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.25)
        p_size = os.path.join(charts_dir, "crater_size_distribution.png")
        plt.tight_layout()
        plt.savefig(p_size)
        plt.close(fig)
        chart_paths["size_distribution"] = p_size

    if confs:
        fig, ax = plt.subplots(figsize=(8, 4.8), dpi=180)
        ax.hist(confs, bins=20, range=(0.0, 1.0), color="#27AE60", edgecolor="#145A32", alpha=0.85)
        ax.axvline(float(np.mean(confs)), color="#D35400", linestyle="--", linewidth=1.6,
                   label=f"Mean Conf: {np.mean(confs):.3f}")
        ax.set_xlabel("YOLO11s-seg Prediction Confidence", fontsize=11)
        ax.set_ylabel("Predicted Crater Count", fontsize=11)
        ax.set_title("Vesta Crater Detection Confidence Distribution", fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.25)
        p_conf = os.path.join(charts_dir, "crater_confidence_distribution.png")
        plt.tight_layout()
        plt.savefig(p_conf)
        plt.close(fig)
        chart_paths["confidence_distribution"] = p_conf

    return chart_paths
