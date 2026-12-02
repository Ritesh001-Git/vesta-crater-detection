"""Reporting, CSV/JSON export, and structured terminal formatting."""

import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def _json_safe(obj: Any) -> Any:
    """Convert NumPy scalars and NaN values into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
    return obj


def export_reports(
    output_dir: str,
    reports_dir: str,
    config: Dict[str, Any],
    all_measurements: List[Dict[str, Any]],
    image_summaries: List[Dict[str, Any]],
    failed_images: List[Dict[str, str]],
    log_lines: List[str],
) -> Dict[str, str]:
    """Write crater_measurements.csv, image_summary.csv, analysis_report.json, processing_log.txt, and README.txt."""
    crater_cols = [
        "image_name", "crater_id", "confidence", "area_px2", "equivalent_diameter_px",
        "major_axis_px", "minor_axis_px", "eccentricity", "circularity", "perimeter_px",
        "centroid_x_px", "centroid_y_px", "bbox_width_px", "bbox_height_px",
        "bbox_x1_px", "bbox_y1_px", "bbox_x2_px", "bbox_y2_px", "ellipse_angle_deg", "unit_basis",
    ]
    df_craters = pd.DataFrame(all_measurements, columns=crater_cols)
    crater_csv = os.path.join(reports_dir, "crater_measurements.csv")
    df_craters.to_csv(crater_csv, index=False)

    df_images = pd.DataFrame(image_summaries)
    image_csv = os.path.join(reports_dir, "image_summary.csv")
    df_images.to_csv(image_csv, index=False)

    total_craters = len(all_measurements)
    num_ok = len(image_summaries)
    total_area_union = sum(int(s["total_crater_area_union_px2"]) for s in image_summaries)
    total_area_sum = sum(int(s["total_crater_area_sum_px2"]) for s in image_summaries)

    report_payload = {
        "pipeline_version": "1.0.0",
        "configuration": config,
        "scientific_limitation": (
            "All spatial measurements are reported strictly in pixel units. "
            "Surface intensity, contrast, local texture, and edge density are 2D optical image "
            "statistics and do not represent 3D terrain elevation, slope, or DEM roughness."
        ),
        "summary_statistics": {
            "total_images_discovered": num_ok + len(failed_images),
            "successfully_processed": num_ok,
            "failed_images": len(failed_images),
            "total_predicted_craters": total_craters,
            "average_detections_per_image": round(total_craters / num_ok, 2) if num_ok > 0 else 0.0,
            "total_predicted_crater_area_union_px2": total_area_union,
            "total_predicted_crater_area_sum_px2": total_area_sum,
        },
        "failed_files": failed_images,
        "image_results": image_summaries,
    }

    report_json = os.path.join(reports_dir, "analysis_report.json")
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(_json_safe(report_payload), f, indent=2)

    log_path = os.path.join(reports_dir, "processing_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    readme_path = os.path.join(output_dir, "README.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(
            "VESTA CRATER DETECTION AND MORPHOLOGICAL ANALYSIS OUTPUT\n"
            "========================================================\n\n"
            f"Model: {config.get('model_path')}\n"
            f"Source: {config.get('source_dir')}\n"
            f"Confidence Threshold: {config.get('confidence_threshold')}\n"
            f"Inference Image Size: {config.get('image_size')}\n"
            f"Device: {config.get('device_label')}\n\n"
            "Directory Contents:\n"
            "- annotated_images/ : Original images with predicted mask contours, boxes, IDs, and confidence.\n"
            "- mask_overlays/    : Transparent segmentation mask overlays on original images.\n"
            "- morphology_maps/  : Grayscale, crater density heatmap, intensity heatmap, and edge/texture maps.\n"
            "- charts/           : Aggregate crater size and confidence distribution histograms.\n"
            "- reports/          : crater_measurements.csv, image_summary.csv, analysis_report.json, processing_log.txt.\n\n"
            "Limitation Note: All geometric measurements are in pixels. Surface maps reflect 2D optical\n"
            "image properties and are not equivalent to DEM-based 3D terrain elevation or slope.\n"
        )

    return {
        "crater_csv": crater_csv,
        "image_csv": image_csv,
        "report_json": report_json,
        "log_path": log_path,
        "readme_path": readme_path,
    }


def print_image_report(
    idx: int,
    total: int,
    summary: Dict[str, Any],
    measurements: List[Dict[str, Any]],
    verbose: bool = False,
    preview_limit: int = 5,
) -> None:
    """Print structured per-image crater detection and morphology summary."""
    print("-" * 56)
    print(f"IMAGE {idx}/{total}: {summary['image_name']}")
    print("-" * 56)
    n = summary["crater_count"]
    print(f"Crater detections: {n}")

    if n > 0:
        print("\nCrater ID   Confidence   Area(px2)   Diameter(px)   Eccentricity")
        to_show = measurements if verbose else measurements[:preview_limit]
        for rec in to_show:
            ecc = f"{rec['eccentricity']:.2f}" if rec["eccentricity"] is not None and np.isfinite(rec["eccentricity"]) else "N/A"
            diam = f"{rec['equivalent_diameter_px']:.2f}" if rec["equivalent_diameter_px"] is not None and np.isfinite(rec["equivalent_diameter_px"]) else "N/A"
            print(f"{rec['crater_id']:<11} {rec['confidence']:<12.2f} {rec['area_px2']:<11} {diam:<14} {ecc}")
        if not verbose and n > preview_limit:
            print(f"... ({n - preview_limit} more craters; use --verbose to print all)")

    print("\nImage morphology (2D optical image-based):")
    print(f"Mean intensity:    {summary['mean_intensity']:.2f} (std: {summary['std_intensity']:.2f})")
    print(f"Image contrast:    {summary['michelson_contrast']:.4f} (local texture: {summary['local_texture_mean']:.2f})")
    print(f"Edge density:      {summary['edge_density']:.5f}")
    print(f"Crater density:    {summary['crater_density_per_mpix']:.2f} craters/Mpx")
    print(f"Total crater area: {summary['total_crater_area_union_px2']} px2 (union)")
    print(f"Crater coverage:   {summary['crater_coverage_pct']:.2f}%")
    print("\n[SUCCESS] Annotated image and morphology outputs saved.")
