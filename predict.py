#!/usr/bin/env python3
"""
Standalone Vesta Crater Detection and Morphological Analysis Pipeline.

Loads a trained YOLO11s-seg checkpoint once, runs instance segmentation across
a directory of Vesta surface images (or a single image), computes pixel-space
crater geometric descriptors and 2D optical surface morphology statistics, and
exports annotated visualizations, morphology maps, charts, and CSV/JSON reports.
"""

import argparse
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from tqdm import tqdm

from vesta_pipeline.crater_measurements import extract_crater_measurements
from vesta_pipeline.device_utils import (
    clear_device_memory,
    format_device_label,
    load_segmentation_model,
    resolve_device,
)
from vesta_pipeline.reporting import export_reports, print_image_report
from vesta_pipeline.surface_morphology import analyze_surface_morphology
from vesta_pipeline.visualization import (
    save_annotated_and_overlay_images,
    save_morphology_maps,
    save_raw_masks,
    save_summary_charts,
)

# ==============================================================================
# EDITABLE DEFAULT CONFIGURATION
# ==============================================================================
V4_MODEL_PATH = "/Users/riteshswain/Downloads/vesta_v4_main_60ep/weights/best.pt"
V5_MODEL_PATH = "Vesta-V5/weights/best.pt"
MODEL_VERSION = "v5"
MODEL_PATH = V5_MODEL_PATH
SOURCE_DIR = "input/vesta_images"
OUTPUT_DIR = "output/vesta_analysis"

CONFIDENCE_THRESHOLD = 0.15
IMAGE_SIZE = 640
DEVICE = "auto"

VISUALIZATION_STYLE = "clean"   # "clean" (green contours + red centroids) or "classic"
SHOW_CRATER_IDS = False
SHOW_CONFIDENCE = False
# ==============================================================================

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone Vesta Crater Detection and Morphological Analysis Pipeline"
    )
    parser.add_argument("--model-version", type=str, default=MODEL_VERSION, choices=["v4", "v5"], help="Model version preset (default: v5)")
    parser.add_argument("--model", type=str, default=None, help="Explicit path to trained YOLO11s-seg best.pt (overrides --model-version)")
    parser.add_argument("--source", type=str, default=SOURCE_DIR, help="Directory of Vesta images or single image path")
    parser.add_argument("--output", type=str, default=None, help="Output directory (auto-maps input/inputN -> output/outputN if omitted)")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD, help="Confidence threshold (default: 0.15)")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE, help="Inference image size (default: 640)")
    parser.add_argument("--device", type=str, default=DEVICE, help="Compute device: auto, cpu, mps, cuda, or GPU index")
    parser.add_argument("--verbose", action="store_true", help="Print all individual crater rows in terminal")
    parser.add_argument("--no-overlay", action="store_true", help="Skip saving transparent mask overlays")
    parser.add_argument("--no-morphology", action="store_true", help="Skip saving 2D morphology maps")
    parser.add_argument("--style", type=str, default=VISUALIZATION_STYLE, choices=["clean", "classic"], help="Visualization style")
    parser.add_argument("--show-ids", action="store_true", default=SHOW_CRATER_IDS, help="Show crater IDs on clean plot")
    parser.add_argument("--show-conf", action="store_true", default=SHOW_CONFIDENCE, help="Show confidence scores on clean plot")
    parser.add_argument("--save-masks", action="store_true", help="Save individual binary masks in masks/")
    parser.add_argument("--overwrite", action="store_true", help="Reuse output directory if it already exists")
    return parser.parse_args()


def resolve_output_dir(source: str, explicit_output: str | None) -> str:
    """Resolve output directory, auto-mapping inputN -> output/outputN when --output is omitted."""
    if explicit_output is not None:
        return explicit_output
    src_name = Path(os.path.normpath(source)).name
    m = re.fullmatch(r"input(\d+)", src_name, flags=re.IGNORECASE)
    if m:
        return os.path.join("output", f"output{m.group(1)}")
    return OUTPUT_DIR


def prepare_output_dir(base_output: str, overwrite: bool = False) -> Dict[str, str]:
    """Create a fresh output directory structure for this execution."""
    out_path = Path(base_output)
    if out_path.exists() and any(out_path.iterdir()) and not overwrite:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_path.parent / f"{out_path.name}_{stamp}"

    subdirs = {
        "root": str(out_path),
        "annotated": str(out_path / "annotated_images"),
        "overlays": str(out_path / "mask_overlays"),
        "morphology": str(out_path / "morphology_maps"),
        "charts": str(out_path / "charts"),
        "reports": str(out_path / "reports"),
    }
    for d in subdirs.values():
        os.makedirs(d, exist_ok=True)
    return subdirs


def discover_images(source: str) -> List[Path]:
    """Discover supported image files from a directory or a single file path."""
    src_path = Path(source)
    if not src_path.exists():
        raise FileNotFoundError(f"Source path does not exist: {source}")
    if src_path.is_file():
        return [src_path]
    files = [
        p for p in sorted(src_path.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def main() -> int:
    args = parse_args()
    log_lines: List[str] = []

    def log(msg: str) -> None:
        log_lines.append(msg)

    print("=" * 56)
    print("       VESTA CRATER DETECTION AND ANALYSIS SYSTEM")
    print("=" * 56)
    print()

    try:
        device = resolve_device(args.device)
        device_label = format_device_label(device)
    except Exception as exc:
        print(f"[ERROR] Device initialization failed: {exc}")
        return 1

    model_path = args.model if args.model is not None else (V5_MODEL_PATH if args.model_version == "v5" else V4_MODEL_PATH)

    print(f"[INFO] Loading YOLO11s-seg model ({args.model_version.upper()}: {model_path})...")
    try:
        model = load_segmentation_model(model_path)
    except Exception as exc:
        print(f"[ERROR] Failed to load model from '{model_path}': {exc}")
        return 1
    print("[SUCCESS] Model loaded successfully.\n")

    try:
        image_paths = discover_images(args.source)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1

    if not image_paths:
        print(f"[WARNING] No supported images found in '{args.source}'.")
        return 1

    target_output = resolve_output_dir(args.source, args.output)
    dirs = prepare_output_dir(target_output, overwrite=args.overwrite)

    print(f"[INFO] Source path:          {args.source}")
    print(f"[INFO] Images discovered:    {len(image_paths)}")
    print(f"[INFO] Confidence threshold: {args.conf}")
    print(f"[INFO] Image size:           {args.imgsz}")
    print(f"[INFO] Device:               {device_label}")
    print(f"[INFO] Output directory:     {dirs['root']}\n")

    log(f"Started run at {datetime.now().isoformat()}")
    log(f"Model: {model_path} | Source: {args.source} | Conf: {args.conf} | Imgsz: {args.imgsz} | Device: {device_label}")

    all_measurements: List[Dict[str, Any]] = []
    image_summaries: List[Dict[str, Any]] = []
    failed_images: List[Dict[str, str]] = []

    iterator = tqdm(
        enumerate(image_paths, start=1),
        total=len(image_paths),
        desc="Processing Vesta images",
        unit="img",
        disable=(len(image_paths) <= 1),
    )

    for idx, img_path in iterator:
        img_name = img_path.name
        stem = img_path.stem

        # Read image safely via OpenCV
        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None or image_bgr.size == 0:
            err_msg = "Unreadable or corrupted image file (cv2.imread returned None)"
            tqdm.write(f"\n[WARNING] Skipping '{img_name}': {err_msg}")
            log(f"FAILED {img_name}: {err_msg}")
            failed_images.append({"image_name": img_name, "error": err_msg})
            continue

        orig_h, orig_w = image_bgr.shape[:2]

        try:
            # Sequential single-image inference on resolved device
            results = model.predict(
                source=image_bgr,
                conf=args.conf,
                imgsz=args.imgsz,
                device=device,
                retina_masks=True,
                verbose=False,
            )
            result = results[0]

            measurements, binary_masks = extract_crater_measurements(
                image_name=img_name,
                result=result,
                orig_h=orig_h,
                orig_w=orig_w,
            )

            summary, maps = analyze_surface_morphology(
                image_bgr=image_bgr,
                image_name=img_name,
                measurements=measurements,
                binary_masks=binary_masks,
            )

            save_annotated_and_overlay_images(
                image_bgr=image_bgr,
                stem=stem,
                measurements=measurements,
                binary_masks=binary_masks,
                annotated_dir=dirs["annotated"],
                overlay_dir=dirs["overlays"],
                save_overlay=not args.no_overlay,
                style=args.style,
                show_crater_ids=args.show_ids,
                show_confidence=args.show_conf,
            )

            if args.save_masks:
                save_raw_masks(stem=stem, binary_masks=binary_masks, masks_dir=os.path.join(dirs["root"], "masks"))

            if not args.no_morphology:
                save_morphology_maps(stem=stem, maps=maps, morphology_dir=dirs["morphology"])

            all_measurements.extend(measurements)
            image_summaries.append(summary)
            log(f"OK {img_name}: {summary['crater_count']} craters, coverage={summary['crater_coverage_pct']}%")

            if len(image_paths) <= 10 or args.verbose:
                print_image_report(
                    idx=idx,
                    total=len(image_paths),
                    summary=summary,
                    measurements=measurements,
                    verbose=args.verbose,
                )

        except Exception as exc:
            err_msg = f"Inference/analysis error: {exc}"
            tqdm.write(f"\n[ERROR] Failed on '{img_name}': {err_msg}")
            log(f"FAILED {img_name}: {err_msg}")
            failed_images.append({"image_name": img_name, "error": err_msg})
        finally:
            clear_device_memory(device)

    # Aggregate charts and reports
    save_summary_charts(all_measurements=all_measurements, charts_dir=dirs["charts"])

    config_record = {
        "model_version": args.model_version,
        "model_path": str(model_path),
        "source_dir": str(args.source),
        "output_dir": dirs["root"],
        "confidence_threshold": args.conf,
        "image_size": args.imgsz,
        "device_requested": args.device,
        "device_label": device_label,
    }
    export_reports(
        output_dir=dirs["root"],
        reports_dir=dirs["reports"],
        config=config_record,
        all_measurements=all_measurements,
        image_summaries=image_summaries,
        failed_images=failed_images,
        log_lines=log_lines,
    )

    num_ok = len(image_summaries)
    total_craters = len(all_measurements)
    avg_craters = (total_craters / num_ok) if num_ok > 0 else 0.0
    total_area = sum(int(s["total_crater_area_union_px2"]) for s in image_summaries)

    print()
    print("-" * 56)
    print("FINAL PROCESSING SUMMARY")
    print("-" * 56)
    print(f"Total images discovered:     {len(image_paths)}")
    print(f"Successfully processed:      {num_ok}")
    print(f"Failed images:               {len(failed_images)}")
    print(f"Total predicted craters:     {total_craters}")
    print(f"Average detections/image:    {avg_craters:.2f}")
    print(f"Total predicted crater area: {total_area} px2 (union)")
    print(f"\nResults directory:\n{dirs['root']}/")
    print("\n" + "=" * 56)
    print("ANALYSIS COMPLETED")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    sys.exit(main())
