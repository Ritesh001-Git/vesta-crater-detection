"""Device selection, model loading, and memory management utilities."""

import gc
import os
from typing import Union

import torch
from ultralytics import YOLO


def resolve_device(device_spec: str = "auto") -> Union[int, str]:
    """Resolve compute device from specification ('auto', 'cpu', 'mps', 'cuda', or GPU index)."""
    spec = str(device_spec).strip().lower()
    if spec == "auto":
        if torch.cuda.is_available():
            return 0
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return 0
    if spec == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
        return "mps"
    if spec.isdigit():
        idx = int(spec)
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {idx} requested but CUDA is not available.")
        return idx
    return spec


def format_device_label(device: Union[int, str]) -> str:
    """Return a human-readable description of the active compute device."""
    if isinstance(device, int) or str(device).startswith("cuda"):
        idx = int(device) if isinstance(device, int) else 0
        name = torch.cuda.get_device_name(idx)
        return f"CUDA:{idx} ({name})"
    if str(device) == "mps":
        return "Apple Silicon MPS"
    return "CPU"


def load_segmentation_model(model_path: str) -> YOLO:
    """Load an Ultralytics YOLO segmentation model from a local checkpoint without modifying it."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Trained model checkpoint not found: {model_path}")
    return YOLO(model_path)


def clear_device_memory(device: Union[int, str]) -> None:
    """Release unused cached accelerator memory between batches or at shutdown."""
    gc.collect()
    if isinstance(device, int) or str(device).startswith("cuda"):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elif str(device) == "mps":
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
