"""
02_export_models.py
Export YOLOv8n and RT-DETR-L from PyTorch → ONNX.

TensorRT acceleration is handled at inference time via ONNX Runtime's
TensorrtExecutionProvider (FP16), which compiles and caches engines automatically.
No separate trtexec installation required.

Requirements:
    pip install ultralytics onnx onnxruntime-gpu

Usage:
    python scripts/02_export_models.py [--models yolov8n rtdetr-l]
"""
import argparse
import os
import shutil
from pathlib import Path

import numpy as np

# Add PyTorch CUDA DLLs to PATH so onnxruntime-gpu can find cuBLAS/cuDNN on Windows.
try:
    import torch
    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if _torch_lib not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
except ImportError:
    pass

WEIGHTS_DIR = Path("models/weights")
EXPORTED_DIR = Path("models/exported")
INPUT_SIZE = 640
OPSET = 17


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_gpu():
    import torch
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available. ONNX Runtime will use CPU.")
        return False
    print(f"GPU: {torch.cuda.get_device_name(0)}  CUDA {torch.version.cuda}")
    return True


def _verify_onnx(onnx_path: Path) -> bool:
    import onnx
    import onnxruntime as ort

    print(f"  Verifying ONNX: {onnx_path.name}")
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = sess.get_inputs()[0].name
    dummy = np.random.rand(1, 3, INPUT_SIZE, INPUT_SIZE).astype(np.float32)
    outputs = sess.run(None, {input_name: dummy})
    print(f"  ONNX outputs: {[o.shape for o in outputs]}")
    print(f"  Active providers: {sess.get_providers()}")
    return True


def _export_onnx(model, onnx_path: Path) -> Path:
    """Export a model to ONNX and return the actual output path."""
    exported = model.export(
        format="onnx",
        imgsz=INPUT_SIZE,
        opset=OPSET,
        simplify=True,
        half=False,
        dynamic=False,
    )
    exported_path = Path(str(exported))
    if exported_path.resolve() != onnx_path.resolve():
        exported_path.rename(onnx_path)
    return onnx_path


# ---------------------------------------------------------------------------
# Model-specific export functions
# ---------------------------------------------------------------------------

def export_yolov8n():
    from ultralytics import YOLO

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTED_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== YOLOv8n ===")
    model = YOLO("yolov8n.pt")  # auto-downloads to cwd

    src = Path("yolov8n.pt")
    dst = WEIGHTS_DIR / "yolov8n.pt"
    if src.exists() and not dst.exists():
        shutil.copy(src, dst)
    elif dst.exists():
        print(f"  Weights already at {dst}")

    onnx_path = EXPORTED_DIR / "yolov8n.onnx"
    if not onnx_path.exists():
        print("  Exporting to ONNX...")
        _export_onnx(model, onnx_path)
    else:
        print(f"  ONNX already exists: {onnx_path}")

    _verify_onnx(onnx_path)
    print("  YOLOv8n export complete.")


def export_rtdetr():
    from ultralytics import RTDETR

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTED_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== RT-DETR-L ===")
    model = RTDETR("rtdetr-l.pt")  # auto-downloads

    src = Path("rtdetr-l.pt")
    dst = WEIGHTS_DIR / "rtdetr-l.pt"
    if src.exists() and not dst.exists():
        shutil.copy(src, dst)
    elif dst.exists():
        print(f"  Weights already at {dst}")

    onnx_path = EXPORTED_DIR / "rtdetr-l.onnx"
    if not onnx_path.exists():
        print("  Exporting to ONNX...")
        _export_onnx(model, onnx_path)
    else:
        print(f"  ONNX already exists: {onnx_path}")

    _verify_onnx(onnx_path)
    print("  RT-DETR-L export complete.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Export YOLOv8n / RT-DETR-L to ONNX for GPU inference"
    )
    parser.add_argument("--models", nargs="+", default=["yolov8n", "rtdetr-l"],
                        choices=["yolov8n", "rtdetr-l"])
    args = parser.parse_args()

    _check_gpu()

    if "yolov8n" in args.models:
        export_yolov8n()
    if "rtdetr-l" in args.models:
        export_rtdetr()

    print("\nAll exports complete.")
    print(f"ONNX artifacts: {EXPORTED_DIR.resolve()}")
    print("\nNote: TensorRT engines will be compiled and cached automatically")
    print(f"on first inference run via ORT TensorrtExecutionProvider.")
    print(f"Cache location: {(EXPORTED_DIR / 'trt_cache').resolve()}")


if __name__ == "__main__":
    main()
