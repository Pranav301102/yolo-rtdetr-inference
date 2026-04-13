"""
ModelRegistry: loads and caches all inference engines at startup.
Exposes engines by (model_id, backend) key.

Backends:
  pytorch     — Ultralytics native inference (GPU if available)
  onnx        — ONNX Runtime with CUDAExecutionProvider
  tensorrt    — ONNX Runtime with TensorrtExecutionProvider (FP16, falls back to CUDA)
  torchscript — torch.jit compiled model on GPU (CUDA) or CPU
"""
import os
from pathlib import Path

from .inference_pytorch import PyTorchEngine
from .inference_onnx import ONNXEngine
from .inference_tensorrt import TensorRTEngine
from .inference_torchscript import TorchScriptEngine
from .base import BaseInferenceEngine

# Paths (relative to project root, where uvicorn is launched from)
WEIGHTS = {
    "yolov8n": "models/weights/yolov8n.pt",
    "rtdetr-l": "models/weights/rtdetr-l.pt",
}
ONNX = {
    "yolov8n": "models/exported/yolov8n.onnx",
    "rtdetr-l": "models/exported/rtdetr-l.onnx",
}
# TensorRT uses ORT TensorrtExecutionProvider with ONNX files (engine auto-cached)
TRT = {
    "yolov8n": "models/exported/yolov8n.onnx",
    "rtdetr-l": "models/exported/rtdetr-l.onnx",
}
TORCHSCRIPT = {
    "yolov8n": "models/exported/yolov8n.torchscript",
    "rtdetr-l": "models/exported/rtdetr-l.torchscript",
}

MODELS = ["yolov8n", "rtdetr-l"]
BACKENDS = ["pytorch", "onnx", "tensorrt", "torchscript"]


class ModelRegistry:
    def __init__(self):
        self._engines: dict[tuple[str, str], BaseInferenceEngine] = {}
        self._warmup_done: set[tuple[str, str]] = set()

    def load_all(self):
        force_cpu = os.getenv("FORCE_CPU", "").lower() in ("1", "true", "yes")

        for model_id in MODELS:
            # --- PyTorch ---
            pt_path = WEIGHTS[model_id]
            if Path(pt_path).exists():
                print(f"Loading pytorch/{model_id}...")
                try:
                    self._engines[(model_id, "pytorch")] = PyTorchEngine(model_id, pt_path)
                except Exception as e:
                    print(f"  WARN: pytorch/{model_id} failed: {e}")

            # --- ONNX Runtime (CUDAExecutionProvider) ---
            onnx_path = ONNX[model_id]
            if Path(onnx_path).exists():
                print(f"Loading onnx/{model_id}...")
                try:
                    self._engines[(model_id, "onnx")] = ONNXEngine(model_id, onnx_path)
                except Exception as e:
                    print(f"  WARN: onnx/{model_id} failed: {e}")

            # --- ONNX Runtime (TensorrtExecutionProvider, FP16) ---
            trt_path = TRT[model_id]
            if not force_cpu and Path(trt_path).exists():
                print(f"Loading tensorrt/{model_id}...")
                try:
                    self._engines[(model_id, "tensorrt")] = TensorRTEngine(model_id, trt_path)
                except Exception as e:
                    print(f"  WARN: tensorrt/{model_id} failed: {e}")

            # --- TorchScript (torch.jit, CUDA or CPU fallback) ---
            ts_path = TORCHSCRIPT[model_id]
            if Path(ts_path).exists():
                print(f"Loading torchscript/{model_id}...")
                try:
                    self._engines[(model_id, "torchscript")] = TorchScriptEngine(model_id, ts_path)
                except Exception as e:
                    print(f"  WARN: torchscript/{model_id} failed: {e}")

        # Warmup all loaded engines
        print("Warming up engines...")
        for (model_id, backend), engine in self._engines.items():
            try:
                engine.warmup(n_iters=10)
                self._warmup_done.add((model_id, backend))
            except Exception as e:
                print(f"  WARN: warmup failed for {model_id}/{backend}: {e}")

        print(f"Registry ready: {len(self._engines)} engines loaded.")

    def get(self, model_id: str, backend: str) -> BaseInferenceEngine | None:
        return self._engines.get((model_id, backend))

    def list_models(self) -> list[dict]:
        result = []
        for (model_id, backend), engine in self._engines.items():
            info = engine.model_info.copy()
            info["warmup_done"] = (model_id, backend) in self._warmup_done
            result.append(info)
        return result

    def teardown(self):
        self._engines.clear()


# Singleton
registry = ModelRegistry()
