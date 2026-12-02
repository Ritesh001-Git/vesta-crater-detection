# Asteroid Crater Detection & Morphological Analysis (Vesta V5)

A standalone Python inference and surface-morphology analysis pipeline for detecting and segmenting impact craters on asteroid (4 Vesta) surface imagery using **YOLO11s-seg**.

## Overview

Given a directory of grayscale asteroid surface tiles (or a single image), the pipeline:
1. Runs **YOLO11s-seg** instance segmentation using the trained **Vesta V5** checkpoint (`Vesta-V5/weights/best.pt`).
2. Computes pixel-space crater geometric descriptors (centroid, equivalent diameter, bounding area, circularity, aspect ratio, eccentricity).
3. Performs 2D optical surface morphology analysis (crater spatial density, nearest-neighbor spacing, union cratered area fraction, and roughness/intensity proxies).
4. Exports clean annotated images (green crater boundaries + red center points), transparent mask overlays, morphology heatmaps, summary charts, and CSV/JSON reports.

## Repository Structure

```text
.
├── predict.py                 # Main CLI inference script (defaults to Vesta V5)
├── vesta_pipeline/            # Modular measurement, morphology, visualization, and reporting package
│   ├── __init__.py
│   ├── crater_measurements.py
│   ├── device_utils.py
│   ├── reporting.py
│   ├── surface_morphology.py
│   └── visualization.py
├── Vesta-V5/
│   └── weights/
│       └── best.pt            # Trained YOLO11s-seg V5 model weights
├── input/                     # Sample Vesta asteroid surface images
│   ├── input1/ ... input5/    # Multi-image batches (5 tiles each)
│   ├── input6/ ... input10/   # Single-image test folders
│   └── vesta_simple_test/     # Single quick-test image
├── requirements.txt
└── .gitignore
```

## Prerequisites

- **Python:** 3.10 or higher
- **Hardware:** CPU, NVIDIA GPU (CUDA), or Apple Silicon (MPS) — auto-detected at runtime
- **Git**

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Ritesh001-Git/vesta-crater-detection.git
   cd <your-repo-folder>
   ```

2. **Create and activate a virtual environment:**
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Usage & Testing

### Quick Test (Single Image)
Run inference on the single-image test folder:
```bash
python predict.py --source input/vesta_simple_test --output output/simple_test
```

### Batch Inference on Sample Asteroid Folders
When using `input/input<N>`, the pipeline automatically maps results to `output/output<N>/`:
```bash
# Run V5 model on 5 sample Vesta tiles (outputs to output/output1/)
python predict.py --source input/input1

# Run V5 model on input2 (outputs to output/output2/)
python predict.py --source input/input2
```

### Common CLI Options
```bash
# Adjust confidence threshold or image size
python predict.py --source input/input1 --conf 0.20 --imgsz 640

# Force CPU or specific device (auto, cpu, mps, cuda)
python predict.py --source input/input1 --device cpu

# Overwrite an existing output directory and show crater IDs
python predict.py --source input/input1 --overwrite --show-ids

# Use a custom trained checkpoint
python predict.py --source input/input1 --model path/to/best.pt
```

## Output Structure

After running inference (e.g., on `input/input1`), results are saved under `output/output1/`:
- `annotated_images/` — Original images overlaid with green crater contours and red centroids
- `mask_overlays/` — Transparent segmentation mask overlays
- `morphology_maps/` — 2D crater density and spatial distribution maps
- `charts/` — Summary distribution plots
- `reports/` — `analysis_report.json`, `crater_measurements.csv`, `image_summary.csv`, `processing_log.txt`
