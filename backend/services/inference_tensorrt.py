"""
TensorRT FP16 inference engine.
Uses pycuda for host/device buffer management and CUDA streams.
GPU-accurate timing uses torch.cuda.Event.
"""
import time
import numpy as np
from .base import BaseInferenceEngine
from backend.utils.image_utils import (
    postprocess_yolov8, postprocess_rtdetr, INPUT_SIZE
)


class TensorRTEngine(BaseInferenceEngine):
    def __init__(self, model_id: str, engine_path: str):
        self.model_id = model_id
        self.engine_path = engine_path
        self._engine = None
        self._context = None
        self._bindings: list[int] = []
        self._host_inputs: list = []
        self._host_outputs: list = []
        self._stream = None
        self._output_shapes: list[tuple] = []
        self._load()

    def _load(self):
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa — initializes CUDA context

        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(self.engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            self._engine = runtime.deserialize_cuda_engine(f.read())

        self._context = self._engine.create_execution_context()
        self._stream = cuda.Stream()

        for i in range(self._engine.num_bindings):
            shape = tuple(self._engine.get_binding_shape(i))
            dtype = trt.nptype(self._engine.get_binding_dtype(i))
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            dev_mem = cuda.mem_alloc(nbytes)
            self._bindings.append(int(dev_mem))
            host_mem = cuda.pagelocked_empty(shape, dtype)
            if self._engine.binding_is_input(i):
                self._host_inputs.append(host_mem)
            else:
                self._host_outputs.append(host_mem)
                self._output_shapes.append(shape)

        print(f"  TensorRT [{self.model_id}] engine loaded: {self.engine_path}")
        print(f"  Output shapes: {self._output_shapes}")

    def predict(self, blob: np.ndarray, orig_w: int, orig_h: int,
                conf: float, iou: float) -> tuple[list[dict], float, float, float]:
        import pycuda.driver as cuda

        t_pre = time.perf_counter()
        inp = blob.astype(self._host_inputs[0].dtype)
        np.copyto(self._host_inputs[0], inp.ravel().reshape(self._host_inputs[0].shape))
        t_pre_done = time.perf_counter()

        # GPU-accurate timing
        t_inf = time.perf_counter()
        cuda.memcpy_htod_async(self._bindings[0], self._host_inputs[0], self._stream)
        self._context.execute_async_v2(
            bindings=list(self._bindings),
            stream_handle=self._stream.handle
        )
        n_inputs = len(self._host_inputs)
        for j, host_out in enumerate(self._host_outputs):
            cuda.memcpy_dtoh_async(host_out, self._bindings[n_inputs + j], self._stream)
        self._stream.synchronize()
        t_inf_done = time.perf_counter()

        t_post = time.perf_counter()
        raw_outputs = [ho.copy() for ho in self._host_outputs]

        if self.model_id == "yolov8n":
            # Output shape: [1, 84, 8400] or [84, 8400]
            out0 = raw_outputs[0]
            if out0.ndim == 2:
                out0 = out0[np.newaxis]
            detections = postprocess_yolov8([out0], conf, iou, orig_w, orig_h)
        else:
            # RT-DETR: two outputs — boxes and scores
            out0 = raw_outputs[0]  # [1,300,4] or [300,4]
            out1 = raw_outputs[1]  # [1,300,80] or [300,80]
            if out0.ndim == 2:
                out0 = out0[np.newaxis]
            if out1.ndim == 2:
                out1 = out1[np.newaxis]
            detections = postprocess_rtdetr([out0, out1], conf, orig_w, orig_h)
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
        print(f"  TensorRT [{self.model_id}] warmup done ({n_iters} iters)")

    @property
    def model_info(self) -> dict:
        return {
            "model_id": self.model_id,
            "backend": "tensorrt",
            "input_size": INPUT_SIZE,
            "num_classes": 80,
            "engine_path": self.engine_path,
        }
