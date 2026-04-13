from typing import Literal
from pydantic import BaseModel, Field


class BenchmarkRequest(BaseModel):
    image_b64: str = Field(..., description="Base64-encoded image (JPEG or PNG)")
    backends: list[Literal["pytorch", "onnx", "tensorrt"]] = ["pytorch", "onnx", "tensorrt"]
    models: list[str] = ["yolov8n", "rtdetr-l"]
    n_runs: int = Field(default=20, ge=1, le=200, description="Runs per combination for stable latency")
    confidence: float = Field(default=0.25, ge=0.01, le=1.0)
    iou: float = Field(default=0.45, ge=0.01, le=1.0)
