"""
TorchScript inference engine.

Runs a torch.jit.traced model on CUDA (or CPU fallback).
TorchScript is a distinct acceleration method from ONNX Runtime:
it avoids Python overhead via compiled graph execution.
"""
import time
import numpy as np
import torch
from .base import BaseInferenceEngine
from backend.utils.image_utils import (
    postprocess_yolov8, postprocess_rtdetr, INPUT_SIZE
)


class TorchScriptEngine(BaseInferenceEngine):
    def __init__(self, model_id: str, script_path: str):
        self.model_id = model_id
        self.script_path = script_path
        self._model = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load()

    def _load(self):
        # Try preferred device; fall back to CPU if a forward pass fails (e.g.
        # RT-DETR's position embedding is hardcoded to CPU in Ultralytics export).
        for device in [self._device, torch.device("cpu")]:
            try:
                model = torch.jit.load(self.script_path, map_location=device)
                model.eval()
                dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
                with torch.no_grad():
                    model(dummy)
                self._model = model
                self._device = device
                break
            except Exception as e:
                if device.type == "cpu":
                    raise  # no more fallbacks
                print(f"  TorchScript [{self.model_id}] CUDA failed ({e}), retrying on CPU")
        print(f"  TorchScript [{self.model_id}] loaded on {self._device}: {self.script_path}")

    @torch.no_grad()
    def predict(self, blob: np.ndarray, orig_w: int, orig_h: int,
                conf: float, iou: float) -> tuple[list[dict], float, float, float]:
        t_pre = time.perf_counter()
        tensor = torch.from_numpy(blob).to(self._device)
        t_pre_done = time.perf_counter()

        t_inf = time.perf_counter()
        if self._device.type == "cuda":
            torch.cuda.synchronize()
        raw = self._model(tensor)
        if self._device.type == "cuda":
            torch.cuda.synchronize()
        t_inf_done = time.perf_counter()

        t_post = time.perf_counter()
        # Convert outputs back to numpy for postprocessing
        if isinstance(raw, (list, tuple)):
            outputs = [r.cpu().numpy() for r in raw]
        else:
            outputs = [raw.cpu().numpy()]

        if self.model_id == "yolov8n":
            detections = postprocess_yolov8(outputs, conf, iou, orig_w, orig_h)
        else:
            detections = postprocess_rtdetr(outputs, conf, orig_w, orig_h)
        t_post_done = time.perf_counter()

        return (
            detections,
            (t_inf_done - t_inf) * 1000,
            (t_pre_done - t_pre) * 1000,
            (t_post_done - t_post) * 1000,
        )

    def warmup(self, n_iters: int = 10) -> None:
        dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, device=self._device)
        with torch.no_grad():
            for _ in range(n_iters):
                self._model(dummy)
        if self._device.type == "cuda":
            torch.cuda.synchronize()
        print(f"  TorchScript [{self.model_id}] warmup done ({n_iters} iters)")

    @property
    def model_info(self) -> dict:
        return {
            "model_id": self.model_id,
            "backend": "torchscript",
            "input_size": INPUT_SIZE,
            "num_classes": 80,
            "engine_path": self.script_path,
            "device": str(self._device),
        }
