"""
PyTorch baseline inference using Ultralytics YOLO/RTDETR.
Serves as the accuracy reference. No special postprocessing needed.
"""
import time
import numpy as np
from .base import BaseInferenceEngine
from backend.utils.image_utils import class_name, INPUT_SIZE


class PyTorchEngine(BaseInferenceEngine):
    def __init__(self, model_id: str, weights_path: str):
        self.model_id = model_id
        self.weights_path = weights_path
        self._model = None
        self._load()

    def _load(self):
        if self.model_id == "yolov8n":
            from ultralytics import YOLO
            self._model = YOLO(self.weights_path)
        elif self.model_id == "rtdetr-l":
            from ultralytics import RTDETR
            self._model = RTDETR(self.weights_path)
        else:
            raise ValueError(f"Unknown model_id: {self.model_id}")

    def predict(self, blob: np.ndarray, orig_w: int, orig_h: int,
                conf: float, iou: float) -> tuple[list[dict], float, float, float]:
        # PyTorch engine ignores blob — re-runs from original dimensions
        # For consistent benchmarking we use the blob shape as a dummy image
        import torch
        import cv2

        t_pre = time.perf_counter()
        # Reconstruct uint8 image from blob for Ultralytics
        img_chw = (blob[0] * 255).clip(0, 255).astype(np.uint8)  # [3,H,W]
        img_hwc = np.transpose(img_chw, (1, 2, 0))               # [H,W,3] RGB
        img_bgr = cv2.cvtColor(img_hwc, cv2.COLOR_RGB2BGR)
        t_pre_done = time.perf_counter()

        t_inf = time.perf_counter()
        results = self._model.predict(img_bgr, conf=conf, iou=iou, verbose=False, imgsz=INPUT_SIZE)
        t_inf_done = time.perf_counter()

        t_post = time.perf_counter()
        detections = []
        result = results[0]
        # Scale back to original image dimensions
        scale_x = orig_w / INPUT_SIZE
        scale_y = orig_h / INPUT_SIZE
        if result.boxes is not None:
            for box in result.boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                bx1 *= scale_x; bx2 *= scale_x
                by1 *= scale_y; by2 *= scale_y
                cid = int(box.cls[0])
                detections.append({
                    "x1": bx1, "y1": by1, "x2": bx2, "y2": by2,
                    "width": bx2 - bx1, "height": by2 - by1,
                    "confidence": float(box.conf[0]),
                    "class_id": cid,
                    "class_name": class_name(cid),
                })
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
            self.predict(dummy, INPUT_SIZE, INPUT_SIZE, 0.25, 0.45)

    @property
    def model_info(self) -> dict:
        return {
            "model_id": self.model_id,
            "backend": "pytorch",
            "input_size": INPUT_SIZE,
            "num_classes": 80,
            "engine_path": self.weights_path,
        }
