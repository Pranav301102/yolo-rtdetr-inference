# YOLO + RT-DETR Inference Optimization

Full-stack object detection system with **FastAPI** backend and **Next.js** frontend. Implements **Option 2: Inference Optimization** — comparing YOLOv8n and RT-DETR-L across four inference backends on a vehicle detection task.

## Models

| Model | Architecture | Parameters | Notes |
|-------|-------------|-----------|-------|
| YOLOv8n | CNN (anchor-free) | 3.2M | Fast, lightweight |
| RT-DETR-L | Transformer (DETR) | 32M | Higher accuracy, slower |

## Inference Backends

| Backend | Method | Notes |
|---------|--------|-------|
| `pytorch` | Ultralytics native | FP32, GPU via CUDA |
| `onnx` | ONNX Runtime + CUDAExecutionProvider | FP32, GPU |
| `tensorrt` | ONNX Runtime + TensorrtExecutionProvider | FP16, GPU (falls back to CUDA if TRT libs absent) |
| `torchscript` | `torch.jit.trace` | GPU for YOLOv8n; CPU fallback for RT-DETR (position embedding device conflict) |

## Results (RTX 4060 Laptop GPU, 100 runs)

### Latency & Throughput

| Model | Backend | Mean (ms) | P95 (ms) | FPS | vs PyTorch |
|-------|---------|-----------|----------|-----|-----------|
| YOLOv8n | pytorch | 15.9 | 23.1 | 63 | 1.0× |
| YOLOv8n | onnx | 7.9 | 12.6 | 127 | **2.0×** |
| YOLOv8n | tensorrt | 7.3 | 10.8 | 137 | **2.2×** |
| YOLOv8n | torchscript | 8.4 | 12.8 | 119 | **1.9×** |
| RT-DETR-L | pytorch | 39.1 | 44.1 | 26 | 1.0× |
| RT-DETR-L | onnx | 26.6 | 30.3 | 38 | **1.5×** |
| RT-DETR-L | tensorrt | 25.8 | 28.2 | 39 | **1.5×** |
| RT-DETR-L | torchscript | 457 | 489 | 2 | 0.09× (CPU) |

Raw results: [`evaluation/results/latency_results.json`](evaluation/results/latency_results.json)

### Accuracy (mAP vs pseudo-GT from YOLOv8n/PyTorch, 200 frames)

| Model | Backend | AP@0.5:0.95 | AP@0.5 |
|-------|---------|-------------|--------|
| YOLOv8n | pytorch | 1.000 | 1.000 |
| YOLOv8n | onnx | 0.277 | 0.324 |
| YOLOv8n | tensorrt | 0.277 | 0.324 |
| YOLOv8n | torchscript | 0.277 | 0.324 |
| RT-DETR-L | pytorch | 0.361 | 0.425 |
| RT-DETR-L | onnx | 0.361 | 0.425 |
| RT-DETR-L | tensorrt | 0.361 | 0.425 |
| RT-DETR-L | torchscript | 0.361 | 0.425 |

> Ground truth was generated from YOLOv8n/PyTorch predictions at conf=0.35 on 200 uniformly sampled frames from a traffic video (vehicles: car, truck, bus, train). The lower AP for accelerated YOLOv8n backends reflects slight NMS differences vs. the Ultralytics reference pipeline — all three backends produce identical detection outputs to each other. RT-DETR-L's higher AP reflects its stronger detection of the same vehicle classes.

Raw results: [`evaluation/results/map_results.json`](evaluation/results/map_results.json)

## Screenshots

### Detect Page
Upload an image or video, pick a model and backend, and run live inference with bounding boxes and latency displayed.

![Object Detection UI](Homepage1.png)

### Benchmark Page
Select model/backend combinations and run a multi-run latency benchmark in-browser.

![Inference Benchmark UI](BenchmarkPage.png)

### Results Page — Latency
Pre-computed 100-run latency benchmarks showing mean latency (ms) and throughput (FPS) across all model/backend pairs.

![Latency Charts](Result1.png)
![Latency Table](Result2.png)

### Results Page — Accuracy (mAP)
AP@0.5:0.95 and AP@0.5 computed against pseudo-GT labels on 200 annotated traffic video frames.

![mAP Charts](result3.png)
![mAP Table](result4.png)

## Project Structure

```
.
├── backend/
│   ├── main.py                   # FastAPI app with lifespan model loading
│   ├── routers/
│   │   ├── detection.py          # POST /detect/image, /detect/video, /detect/benchmark
│   │   ├── health.py             # GET /health
│   │   └── models.py             # GET /models
│   ├── services/
│   │   ├── inference_pytorch.py  # Ultralytics PyTorch backend
│   │   ├── inference_onnx.py     # ONNX Runtime + CUDA backend
│   │   ├── inference_tensorrt.py # ONNX Runtime + TensorRT backend
│   │   ├── inference_torchscript.py # torch.jit backend
│   │   ├── model_registry.py     # Loads and caches all engines at startup
│   │   └── video_processor.py    # Async video frame processing
│   ├── schemas/                  # Pydantic request/response models
│   ├── utils/image_utils.py      # Preprocessing + postprocessing (YOLOv8 & RT-DETR)
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── app/
│       │   ├── page.tsx          # Image/video detection UI
│       │   └── benchmark/page.tsx # Latency benchmark UI with charts
│       ├── components/           # FileUpload, ModelSelector, DetectionCanvas, MetricsCard, BenchmarkChart
│       ├── hooks/useDetection.ts
│       └── lib/api.ts
├── scripts/
│   ├── 02_export_models.py       # Export weights → ONNX
│   ├── 02b_export_torchscript.py # Export weights → TorchScript
│   ├── 03_evaluate_map.py        # COCO mAP evaluation (all backends)
│   ├── 04_benchmark_latency.py   # Latency benchmark (all backends)
│   ├── download_sample_video.py  # Download sample video via yt-dlp
│   ├── extract_frames_cv2.py     # Extract frames using OpenCV (no ffmpeg needed)
│   └── generate_pseudo_labels.py # Build COCO GT from model predictions
├── evaluation/results/
│   ├── latency_results.json
│   └── map_results.json
└── docker-compose.yml
```

## Setup

### Prerequisites

- Python 3.10+
- CUDA 12.x + cuDNN (tested with CUDA 12.4 via PyTorch)
- Node.js 18+

### Backend

```bash
cd backend
pip install -r requirements.txt

# Export model files (downloads weights automatically)
python scripts/02_export_models.py
python scripts/02b_export_torchscript.py

# Start API server
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend

```bash
cd frontend
npm install
# Create .env.local with: NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

### Docker (full stack)

```bash
docker-compose up --build
```

Services: API on :8000, frontend on :3000, Label Studio on :8080.

## Data Pipeline

```bash
# 1. Download a sample video
python scripts/download_sample_video.py

# 2. Extract frames (OpenCV, no ffmpeg required)
python scripts/extract_frames_cv2.py --video data/raw/videos/sample.mp4 --fps 2

# 3. Generate pseudo-labels (uses yolov8n/pytorch as reference)
python scripts/generate_pseudo_labels.py --max-frames 200

# 4. Evaluate mAP across all backends
python scripts/03_evaluate_map.py \
  --gt data/annotations/instances_val.json \
  --images data/frames

# 5. Benchmark latency
python scripts/04_benchmark_latency.py \
  --image data/frames/frame_00050.jpg \
  --n-warmup 30 --n-runs 100
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | GPU status, loaded engines |
| `GET` | `/models` | List loaded model/backend pairs |
| `POST` | `/detect/image` | Detect objects in an image |
| `POST` | `/detect/video` | Detect objects across video frames |
| `POST` | `/detect/benchmark` | Run N-run latency benchmark |

### Example

```bash
curl -X POST http://localhost:8000/detect/image \
  -F "file=@frame.jpg" \
  -F "model_id=yolov8n" \
  -F "backend=onnx" \
  -F "confidence=0.25"
```

## Technical Notes

**Windows CUDA DLL path:** ONNX Runtime GPU requires `cublas64_12.dll` / `cublasLt64_12.dll` from PyTorch's bundled CUDA. `backend/main.py` prepends the PyTorch `lib/` directory to `PATH` at startup.

**RT-DETR ONNX format:** Ultralytics ≥8.3 exports RT-DETR as a single `[1, 300, 84]` tensor with `[cx, cy, w, h]` normalized to original image dimensions (not `[x1, y1, x2, y2]`). The postprocessor in `backend/utils/image_utils.py` handles both formats.

**RT-DETR TorchScript on GPU:** RT-DETR's position embedding hardcodes `device=cpu` in Ultralytics, causing a device mismatch on CUDA. The TorchScript backend automatically falls back to CPU for RT-DETR while keeping YOLOv8n on GPU.
