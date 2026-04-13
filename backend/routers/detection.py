import base64
import logging
import time
import traceback
from typing import Annotated

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

logger = logging.getLogger(__name__)

from backend.schemas.request import BenchmarkRequest
from backend.schemas.response import (
    BenchmarkEntry,
    BenchmarkResponse,
    BoundingBox,
    DetectionResponse,
    VideoDetectionResponse,
)
from backend.services.model_registry import registry
from backend.services.video_processor import process_video
from backend.utils.image_utils import decode_image, preprocess

router = APIRouter(prefix="/detect", tags=["detection"])

MAX_IMAGE_BYTES = 10 * 1024 * 1024   # 10 MB
MAX_VIDEO_BYTES = 200 * 1024 * 1024  # 200 MB


# ---------------------------------------------------------------------------
# Image detection
# ---------------------------------------------------------------------------

@router.post("/image", response_model=DetectionResponse)
async def detect_image(
    file: Annotated[UploadFile, File(description="JPEG or PNG image")],
    model_id: Annotated[str, Form()] = "yolov8n",
    backend: Annotated[str, Form()] = "tensorrt",
    confidence: Annotated[float, Form(ge=0.01, le=1.0)] = 0.25,
    iou: Annotated[float, Form(ge=0.01, le=1.0)] = 0.45,
):
    data = await file.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB)")

    engine = registry.get(model_id, backend)
    if engine is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' with backend '{backend}' is not loaded. "
                   f"Available: {[f'{m}/{b}' for (m,b) in registry._engines]}",
        )

    img = decode_image(data)
    orig_h, orig_w = img.shape[:2]
    blob, _, _ = preprocess(img)

    try:
        detections, inf_ms, pre_ms, post_ms = engine.predict(blob, orig_w, orig_h, confidence, iou)
    except Exception as exc:
        logger.error("Inference failed for %s/%s: %s", model_id, backend, traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(exc))

    return DetectionResponse(
        model_id=model_id,
        backend=backend,
        detections=[BoundingBox(**d) for d in detections],
        inference_time_ms=round(inf_ms, 2),
        preprocess_time_ms=round(pre_ms, 2),
        postprocess_time_ms=round(post_ms, 2),
        image_width=orig_w,
        image_height=orig_h,
    )


# ---------------------------------------------------------------------------
# Video detection
# ---------------------------------------------------------------------------

@router.post("/video", response_model=VideoDetectionResponse)
async def detect_video(
    file: Annotated[UploadFile, File(description="MP4 or AVI video")],
    model_id: Annotated[str, Form()] = "yolov8n",
    backend: Annotated[str, Form()] = "tensorrt",
    confidence: Annotated[float, Form(ge=0.01, le=1.0)] = 0.25,
    iou: Annotated[float, Form(ge=0.01, le=1.0)] = 0.45,
    sample_rate: Annotated[int, Form(ge=1, le=60)] = 5,
):
    data = await file.read()
    if len(data) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Video too large (max 200 MB)")

    engine = registry.get(model_id, backend)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Model {model_id}/{backend} not loaded")

    result = await process_video(data, engine, confidence, iou, sample_rate)

    return VideoDetectionResponse(
        model_id=model_id,
        backend=backend,
        **result,
    )


# ---------------------------------------------------------------------------
# Benchmark endpoint
# ---------------------------------------------------------------------------

@router.post("/benchmark", response_model=BenchmarkResponse)
async def benchmark(req: BenchmarkRequest):
    img_bytes = base64.b64decode(req.image_b64)
    img = decode_image(img_bytes)
    orig_h, orig_w = img.shape[:2]
    blob, _, _ = preprocess(img)

    results: list[BenchmarkEntry] = []
    for model_id in req.models:
        for backend in req.backends:
            engine = registry.get(model_id, backend)
            if engine is None:
                continue

            latencies: list[float] = []
            last_detections: list[dict] = []
            for _ in range(req.n_runs):
                dets, inf_ms, _, _ = engine.predict(blob, orig_w, orig_h, req.confidence, req.iou)
                latencies.append(inf_ms)
                last_detections = dets

            arr = np.array(latencies)
            results.append(BenchmarkEntry(
                model_id=model_id,
                backend=backend,
                mean_latency_ms=round(float(np.mean(arr)), 2),
                p50_ms=round(float(np.percentile(arr, 50)), 2),
                p95_ms=round(float(np.percentile(arr, 95)), 2),
                p99_ms=round(float(np.percentile(arr, 99)), 2),
                fps=round(float(1000 / np.mean(arr)), 1),
                detections=[BoundingBox(**d) for d in last_detections],
            ))

    return BenchmarkResponse(results=results)
