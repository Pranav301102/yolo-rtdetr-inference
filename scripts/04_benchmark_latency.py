"""
04_benchmark_latency.py
Benchmark inference latency across model × backend combinations.
Uses torch.cuda.Event for GPU-accurate timing.

Backends:
  pytorch  — Ultralytics PyTorch baseline
  onnx     — ONNX Runtime with CUDAExecutionProvider
  tensorrt — ONNX Runtime with TensorrtExecutionProvider (FP16)

Requirements:
    pip install torch ultralytics onnxruntime-gpu opencv-python-headless

Usage:
    python scripts/04_benchmark_latency.py [--image path/to/test.jpg] [--n-warmup 50] [--n-runs 200]
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

# Add PyTorch CUDA DLLs to PATH so onnxruntime-gpu can find cuBLAS/cuDNN on Windows.
_torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
if _torch_lib not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")

INPUT_SIZE = 640


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(img_path: str) -> np.ndarray:
    img = cv2.imread(img_path) if img_path else None
    if img is None:
        img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (INPUT_SIZE, INPUT_SIZE))
    blob = img_resized.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis]
    return np.ascontiguousarray(blob)


# ---------------------------------------------------------------------------
# Engine loaders (cached)
# ---------------------------------------------------------------------------

_cache: dict = {}


def get_pytorch_model(model_name: str):
    from ultralytics import YOLO, RTDETR
    key = f"pt_{model_name}"
    if key not in _cache:
        path = "models/weights/yolov8n.pt" if model_name == "yolov8n" else "models/weights/rtdetr-l.pt"
        _cache[key] = YOLO(path) if model_name == "yolov8n" else RTDETR(path)
    return _cache[key]


def _get_ort_session(model_name: str, use_tensorrt: bool):
    import onnxruntime as ort
    key = f"{'trt' if use_tensorrt else 'onnx'}_{model_name}"
    if key not in _cache:
        onnx_path = ("models/exported/yolov8n.onnx"
                     if model_name == "yolov8n"
                     else "models/exported/rtdetr-l.onnx")
        if use_tensorrt:
            cache_dir = str(Path(onnx_path).parent / "trt_cache")
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            providers = [
                ("TensorrtExecutionProvider", {
                    "device_id": 0,
                    "trt_max_workspace_size": 4 * 1024 * 1024 * 1024,
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": cache_dir,
                }),
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        _cache[key] = ort.InferenceSession(onnx_path, providers=providers)
        print(f"  {key} active providers: {_cache[key].get_providers()}")
    return _cache[key]


# ---------------------------------------------------------------------------
# Single-run inference calls
# ---------------------------------------------------------------------------

def infer_pytorch(model, blob: np.ndarray):
    img_tensor = torch.from_numpy(blob)
    if torch.cuda.is_available():
        img_tensor = img_tensor.cuda()
    _ = model.predict(img_tensor, verbose=False)


def infer_onnx(sess, blob: np.ndarray):
    _ = sess.run(None, {sess.get_inputs()[0].name: blob})


# TensorRT uses the same ORT call — provider selection happens at session creation
infer_tensorrt = infer_onnx


def get_torchscript_model(model_name: str):
    key = f"ts_{model_name}"
    if key not in _cache:
        ts_path = ("models/exported/yolov8n.torchscript"
                   if model_name == "yolov8n"
                   else "models/exported/rtdetr-l.torchscript")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            m = torch.jit.load(ts_path, map_location=device)
            m.eval()
            dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
            with torch.no_grad():
                m(dummy)
        except Exception:
            device = torch.device("cpu")
            m = torch.jit.load(ts_path, map_location=device)
            m.eval()
        _cache[key] = (m, device)
    return _cache[key]


def infer_torchscript(model_device, blob: np.ndarray):
    model, device = model_device
    tensor = torch.from_numpy(blob).to(device)
    with torch.no_grad():
        _ = model(tensor)


# ---------------------------------------------------------------------------
# Benchmarking with torch.cuda.Event timing
# ---------------------------------------------------------------------------

def benchmark(fn, args: tuple, n_warmup: int, n_runs: int) -> dict:
    for _ in range(n_warmup):
        fn(*args)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    latencies = []
    for _ in range(n_runs):
        if torch.cuda.is_available():
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn(*args)
            end.record()
            torch.cuda.synchronize()
            latencies.append(start.elapsed_time(end))
        else:
            import time
            t0 = time.perf_counter()
            fn(*args)
            latencies.append((time.perf_counter() - t0) * 1000)

    arr = np.array(latencies)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "fps": float(1000 / np.mean(arr)),
        "n_runs": n_runs,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Benchmark inference latency")
    parser.add_argument("--image", default=None, help="Test image (random blob if omitted)")
    parser.add_argument("--models", nargs="+", default=["yolov8n", "rtdetr-l"])
    parser.add_argument("--backends", nargs="+", default=["pytorch", "onnx", "tensorrt", "torchscript"])
    parser.add_argument("--n-warmup", type=int, default=50)
    parser.add_argument("--n-runs", type=int, default=200)
    parser.add_argument("--output", default="evaluation/results/latency_results.json")
    args = parser.parse_args()

    blob = preprocess(args.image or "")
    all_results = {}

    header = f"{'Model':<12} {'Backend':<12} {'Mean(ms)':>10} {'P50(ms)':>8} {'P95(ms)':>8} {'FPS':>8}"
    print(f"\n{header}")
    print("-" * 62)

    for model_name in args.models:
        for backend in args.backends:
            key = f"{model_name}/{backend}"
            print(f"Benchmarking {key}...", end=" ", flush=True)
            try:
                if backend == "pytorch":
                    model = get_pytorch_model(model_name)
                    stats = benchmark(infer_pytorch, (model, blob), args.n_warmup, args.n_runs)
                elif backend == "onnx":
                    sess = _get_ort_session(model_name, use_tensorrt=False)
                    stats = benchmark(infer_onnx, (sess, blob), args.n_warmup, args.n_runs)
                elif backend == "tensorrt":
                    sess = _get_ort_session(model_name, use_tensorrt=True)
                    stats = benchmark(infer_tensorrt, (sess, blob), args.n_warmup, args.n_runs)
                elif backend == "torchscript":
                    model_device = get_torchscript_model(model_name)
                    stats = benchmark(infer_torchscript, (model_device, blob), args.n_warmup, args.n_runs)
                else:
                    raise ValueError(f"Unknown backend: {backend}")

                all_results[key] = stats
                print(f"→  {model_name:<12} {backend:<12} "
                      f"{stats['mean_ms']:>10.2f} {stats['p50_ms']:>8.2f} "
                      f"{stats['p95_ms']:>8.2f} {stats['fps']:>8.1f}")
            except Exception as e:
                print(f"ERROR: {e}")
                all_results[key] = {"error": str(e)}

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nLatency results saved to {output_path}")

    print("\n--- Speedup vs PyTorch baseline ---")
    for model_name in args.models:
        baseline_key = f"{model_name}/pytorch"
        if baseline_key in all_results and "mean_ms" in all_results[baseline_key]:
            baseline_ms = all_results[baseline_key]["mean_ms"]
            for acc in ["onnx", "tensorrt", "torchscript"]:
                cmp_key = f"{model_name}/{acc}"
                if cmp_key in all_results and "mean_ms" in all_results[cmp_key]:
                    speedup = baseline_ms / all_results[cmp_key]["mean_ms"]
                    print(f"  {model_name} {acc}: {speedup:.2f}x speedup over pytorch")


if __name__ == "__main__":
    main()
