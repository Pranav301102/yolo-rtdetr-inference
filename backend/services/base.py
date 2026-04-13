from abc import ABC, abstractmethod
import numpy as np


class BaseInferenceEngine(ABC):
    """Common interface for all inference backends."""

    @abstractmethod
    def predict(self, blob: np.ndarray, orig_w: int, orig_h: int,
                conf: float, iou: float) -> tuple[list[dict], float, float, float]:
        """
        Returns (detections, inference_ms, preprocess_ms, postprocess_ms).
        blob: preprocessed [1,3,H,W] float32 array.
        """
        ...

    @abstractmethod
    def warmup(self, n_iters: int = 10) -> None:
        """Run n_iters forward passes to warm up the engine."""
        ...

    @property
    @abstractmethod
    def model_info(self) -> dict:
        """Return dict with model_id, backend, input_size, num_classes, engine_path."""
        ...
