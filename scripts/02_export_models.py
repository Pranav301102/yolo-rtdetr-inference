"""
02_export_models.py
Export YOLOv8n and RT-DETR-L from PyTorch → ONNX → TensorRT FP16.

Requirements (cloud GPU):
    pip install ultralytics onnx onnxruntime-gpu tensorrt pycuda

Usage:
    python scripts/02_export_models.py [--models yolov8n rtdetr-l] [--skip-tensorrt]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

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
        print("WARNING: CUDA not available. TensorRT export will be skipped.")
        return False
    print(f"GPU: {torch.cuda.get_device_name(0)}  CUDA {torch.version.cuda}")
    return True


def _verify_onnx(onnx_path: Path, input_name: str, input_shape: tuple) -> bool:
    import onnx
    import onnxruntime as ort

    print(f"  Verifying ONNX: {onnx_path.name}")
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    dummy = np.random.rand(*input_shape).astype(np.float32)
    outputs = sess.run(None, {input_name: dummy})
    print(f"  ONNX outputs: {[o.shape for o in outputs]}")
    return True


def _build_tensorrt(onnx_path: Path, engine_path: Path, fp16: bool = True, workspace_mb: int = 4096):
    """Build TensorRT engine via trtexec subprocess."""
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--workspace={workspace_mb}",
        "--iterations=50",
        "--avgRuns=10",
    ]
    if fp16:
        cmd.append("--fp16")
    print(f"  Building TensorRT engine: {engine_path.name}")
    print(f"  Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("trtexec stdout:", result.stdout[-2000:])
        print("trtexec stderr:", result.stderr[-2000:])
        raise RuntimeError(f"trtexec failed for {onnx_path}")
    print(f"  Engine saved: {engine_path}")


def _verify_tensorrt(engine_path: Path, input_shape: tuple) -> bool:
    """Load TensorRT engine and run one forward pass."""
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401

        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            engine = runtime.deserialize_cuda_engine(f.read())

        context = engine.create_execution_context()
        # Allocate host/device buffers for first input/output binding
        bindings = []
        for i in range(engine.num_bindings):
            shape = tuple(engine.get_binding_shape(i))
            dtype = trt.nptype(engine.get_binding_dtype(i))
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            dev_mem = cuda.mem_alloc(nbytes)
            bindings.append(int(dev_mem))

        dummy = np.random.rand(*input_shape).astype(np.float32)
        cuda.memcpy_htod(bindings[0], dummy)
        context.execute_v2(bindings)
        print(f"  TensorRT engine verified: {engine_path.name}")
        return True
    except Exception as e:
        print(f"  WARNING: TensorRT verification failed: {e}")
        return False


# ---------------------------------------------------------------------------
# Model-specific export functions
# ---------------------------------------------------------------------------

def export_yolov8n(skip_tensorrt: bool):
    from ultralytics import YOLO

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTED_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== YOLOv8n ===")
    model = YOLO("yolov8n.pt")  # downloads automatically
    # Copy weights to our directory
    import shutil
    src = Path("yolov8n.pt")
    dst = WEIGHTS_DIR / "yolov8n.pt"
    if src.exists() and not dst.exists():
        shutil.copy(src, dst)

    # Export ONNX
    onnx_path = EXPORTED_DIR / "yolov8n.onnx"
    print("  Exporting to ONNX...")
    model.export(
        format="onnx",
        imgsz=INPUT_SIZE,
        opset=OPSET,
        simplify=True,
        half=False,
        dynamic=False,
    )
    # Ultralytics saves next to .pt; move it
    generated = Path("yolov8n.onnx")
    if generated.exists():
        generated.rename(onnx_path)
    elif not onnx_path.exists():
        onnx_path = Path("yolov8n.onnx")  # fallback

    # ONNX output for YOLOv8 is [1, 84, 8400] — raw anchors, needs NMS
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    _verify_onnx(onnx_path, input_name, (1, 3, INPUT_SIZE, INPUT_SIZE))

    # Export TensorRT
    if not skip_tensorrt:
        engine_path = EXPORTED_DIR / "yolov8n_fp16.engine"
        _build_tensorrt(onnx_path, engine_path, fp16=True)
        _verify_tensorrt(engine_path, (1, 3, INPUT_SIZE, INPUT_SIZE))

    print("  YOLOv8n export complete.")


def export_rtdetr(skip_tensorrt: bool):
    from ultralytics import RTDETR

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTED_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== RT-DETR-L ===")
    model = RTDETR("rtdetr-l.pt")  # downloads automatically
    import shutil
    src = Path("rtdetr-l.pt")
    dst = WEIGHTS_DIR / "rtdetr-l.pt"
    if src.exists() and not dst.exists():
        shutil.copy(src, dst)

    onnx_path = EXPORTED_DIR / "rtdetr-l.onnx"
    print("  Exporting to ONNX...")
    model.export(
        format="onnx",
        imgsz=INPUT_SIZE,
        opset=OPSET,
        simplify=True,
        half=False,
        dynamic=False,
    )
    generated = Path("rtdetr-l.onnx")
    if generated.exists():
        generated.rename(onnx_path)

    # RT-DETR ONNX outputs are pre-decoded: boxes [1,300,4] + scores [1,300,80]
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    _verify_onnx(onnx_path, input_name, (1, 3, INPUT_SIZE, INPUT_SIZE))

    if not skip_tensorrt:
        engine_path = EXPORTED_DIR / "rtdetr-l_fp16.engine"
        _build_tensorrt(onnx_path, engine_path, fp16=True)
        _verify_tensorrt(engine_path, (1, 3, INPUT_SIZE, INPUT_SIZE))

    print("  RT-DETR-L export complete.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Export detection models to ONNX and TensorRT")
    parser.add_argument("--models", nargs="+", default=["yolov8n", "rtdetr-l"],
                        choices=["yolov8n", "rtdetr-l"], help="Which models to export")
    parser.add_argument("--skip-tensorrt", action="store_true",
                        help="Skip TensorRT engine build (ONNX only)")
    args = parser.parse_args()

    has_gpu = _check_gpu()
    if not has_gpu:
        args.skip_tensorrt = True

    if "yolov8n" in args.models:
        export_yolov8n(args.skip_tensorrt)
    if "rtdetr-l" in args.models:
        export_rtdetr(args.skip_tensorrt)

    print("\nAll exports complete.")
    print(f"Artifacts in: {EXPORTED_DIR.resolve()}")


if __name__ == "__main__":
    main()
