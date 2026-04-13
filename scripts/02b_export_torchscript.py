"""
02b_export_torchscript.py
Export YOLOv8n and RT-DETR-L to TorchScript (torch.jit.trace) on CUDA.

TorchScript eliminates Python interpreter overhead and enables
graph-level optimisations. Combined with ONNX+CUDA, this gives
two distinct inference acceleration methods for the assignment.

Requirements:
    pip install ultralytics torch

Usage:
    python scripts/02b_export_torchscript.py [--models yolov8n rtdetr-l]
"""
import argparse
from pathlib import Path

import numpy as np
import torch

WEIGHTS_DIR = Path("models/weights")
EXPORTED_DIR = Path("models/exported")
INPUT_SIZE = 640


def _check_gpu():
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available. TorchScript will run on CPU.")
        return False
    print(f"GPU: {torch.cuda.get_device_name(0)}  CUDA {torch.version.cuda}")
    return True


def _export(model_id: str, pt_path: str):
    from ultralytics import YOLO, RTDETR
    import shutil

    out_path = EXPORTED_DIR / f"{model_id}.torchscript"
    if out_path.exists():
        print(f"  TorchScript already exists: {out_path}")
        return

    if model_id == "yolov8n":
        ul_model = YOLO(pt_path)
    else:
        ul_model = RTDETR(pt_path)

    print(f"  Exporting {model_id} via Ultralytics TorchScript export...")
    exported = ul_model.export(format="torchscript", imgsz=INPUT_SIZE, optimize=False)
    exported_path = Path(str(exported))

    # Move to our export directory
    if exported_path.resolve() != out_path.resolve():
        exported_path.rename(out_path)
    print(f"  Saved: {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")

    # Verify by loading and running one forward pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = torch.jit.load(str(out_path), map_location=device)
    loaded.eval()
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
    with torch.no_grad():
        out = loaded(dummy)
    if isinstance(out, (list, tuple)):
        shapes = [tuple(o.shape) for o in out]
    else:
        shapes = [tuple(out.shape)]
    print(f"  Verified on {device}. Output shapes: {shapes}")


def main():
    parser = argparse.ArgumentParser(description="Export models to TorchScript")
    parser.add_argument("--models", nargs="+", default=["yolov8n", "rtdetr-l"],
                        choices=["yolov8n", "rtdetr-l"])
    args = parser.parse_args()

    EXPORTED_DIR.mkdir(parents=True, exist_ok=True)
    _check_gpu()

    model_paths = {
        "yolov8n": str(WEIGHTS_DIR / "yolov8n.pt"),
        "rtdetr-l": str(WEIGHTS_DIR / "rtdetr-l.pt"),
    }

    for model_id in args.models:
        print(f"\n=== {model_id} ===")
        _export(model_id, model_paths[model_id])

    print("\nTorchScript export complete.")


if __name__ == "__main__":
    main()
