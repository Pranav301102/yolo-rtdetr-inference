"""
Process video files frame-by-frame using a given inference engine.
"""
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .base import BaseInferenceEngine
from backend.utils.image_utils import preprocess, INPUT_SIZE
from backend.schemas.response import FrameDetection, BoundingBox


async def process_video(
    video_bytes: bytes,
    engine: BaseInferenceEngine,
    conf: float,
    iou: float,
    sample_rate: int = 5,
) -> dict:
    """
    Write video to a temp file, extract every Nth frame, run inference.
    Returns dict matching VideoDetectionResponse fields.
    """
    import time

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        raise ValueError("Could not open video file")

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_results: list[FrameDetection] = []
    frame_idx = 0
    processed = 0
    total_inf_ms = 0.0

    t_total_start = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_rate == 0:
            blob, orig_w, orig_h = preprocess(frame, INPUT_SIZE)
            detections, inf_ms, _, _ = engine.predict(blob, orig_w, orig_h, conf, iou)

            bbox_objs = [BoundingBox(**d) for d in detections]
            frame_results.append(FrameDetection(
                frame_idx=frame_idx,
                timestamp_s=round(frame_idx / fps_video, 3),
                detections=bbox_objs,
                inference_time_ms=round(inf_ms, 2),
            ))
            total_inf_ms += inf_ms
            processed += 1

        frame_idx += 1

    cap.release()
    Path(tmp_path).unlink(missing_ok=True)

    total_ms = (time.perf_counter() - t_total_start) * 1000
    avg_inf_ms = total_inf_ms / processed if processed > 0 else 0.0

    return {
        "total_frames_processed": processed,
        "frames": frame_results,
        "avg_inference_time_ms": round(avg_inf_ms, 2),
        "total_processing_time_ms": round(total_ms, 2),
    }
