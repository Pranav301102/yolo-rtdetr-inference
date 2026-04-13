"""
ONNX Runtime inference with CUDAExecutionProvider.
Falls back to CPUExecutionProvider if CUDA is unavailable.
"""
import time
import numpy as np
from .base import BaseInferenceEngine
from backend.utils.image_utils import (
    postprocess_yolov8, postprocess_rtdetr, INPUT_SIZE
)


class ONNXEngine(BaseInferenceEngine):
    def __init__(self, model_id: str, onnx_path: str):
        self.model_id = model_id
        self.onnx_path = onnx_path
        self._session = None
        self._input_name = None
        self._load()

    def _load(self):
        import onnxruntime as ort
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._session = ort.InferenceSession(self.onnx_path, providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        active = self._session.get_providers()
        print(f"  ONNX [{self.model_id}] providers: {active}")

    def predict(self, blob: np.ndarray, orig_w: int, orig_h: int,
                conf: float, iou: float) -> tuple[list[dict], float, float, float]:
        t_pre = time.perf_counter()
        inp = blob.astype(np.float32)
        t_pre_done = time.perf_counter()

        t_inf = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: inp})
        t_inf_done = time.perf_counter()

        t_post = time.perf_counter()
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
        dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        for _ in range(n_iters):
            self._session.run(None, {self._input_name: dummy})

    @property
    def model_info(self) -> dict:
        return {
            "model_id": self.model_id,
            "backend": "onnx",
            "input_size": INPUT_SIZE,
            "num_classes": 80,
            "engine_path": self.onnx_path,
        }
