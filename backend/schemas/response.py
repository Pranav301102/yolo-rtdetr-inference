from typing import Literal
from pydantic import BaseModel


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float
    confidence: float
    class_id: int
    class_name: str


class DetectionResponse(BaseModel):
    model_id: str
    backend: Literal["pytorch", "onnx", "tensorrt", "torchscript"]
    detections: list[BoundingBox]
    inference_time_ms: float
    preprocess_time_ms: float
    postprocess_time_ms: float
    image_width: int
    image_height: int


class FrameDetection(BaseModel):
    frame_idx: int
    timestamp_s: float
    detections: list[BoundingBox]
    inference_time_ms: float


class VideoDetectionResponse(BaseModel):
    model_id: str
    backend: str
    total_frames_processed: int
    frames: list[FrameDetection]
    avg_inference_time_ms: float
    total_processing_time_ms: float


class BenchmarkEntry(BaseModel):
    model_id: str
    backend: str
    mean_latency_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    fps: float
    detections: list[BoundingBox]


class BenchmarkResponse(BaseModel):
    results: list[BenchmarkEntry]


class ModelInfo(BaseModel):
    model_id: str
    backend: str
    input_size: int
    num_classes: int
    warmup_done: bool
    engine_path: str | None = None


class HealthResponse(BaseModel):
    status: str
    gpu: str | None
    models_loaded: int
    cuda_available: bool
