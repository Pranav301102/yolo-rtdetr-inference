export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  width: number;
  height: number;
  confidence: number;
  class_id: number;
  class_name: string;
}

export interface DetectionResponse {
  model_id: string;
  backend: string;
  detections: BoundingBox[];
  inference_time_ms: number;
  preprocess_time_ms: number;
  postprocess_time_ms: number;
  image_width: number;
  image_height: number;
}

export interface FrameDetection {
  frame_idx: number;
  timestamp_s: number;
  detections: BoundingBox[];
  inference_time_ms: number;
}

export interface VideoDetectionResponse {
  model_id: string;
  backend: string;
  total_frames_processed: number;
  frames: FrameDetection[];
  avg_inference_time_ms: number;
  total_processing_time_ms: number;
}

export interface BenchmarkEntry {
  model_id: string;
  backend: string;
  mean_latency_ms: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  fps: number;
  detections: BoundingBox[];
}

export interface BenchmarkResponse {
  results: BenchmarkEntry[];
}

export interface ModelInfo {
  model_id: string;
  backend: string;
  input_size: number;
  num_classes: number;
  warmup_done: boolean;
  engine_path: string | null;
}

export interface HealthResponse {
  status: string;
  gpu: string | null;
  models_loaded: number;
  cuda_available: boolean;
}
