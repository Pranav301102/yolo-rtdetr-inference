"""
04_benchmark_latency.py
Benchmark inference latency across model × backend combinations.
Uses torch.cuda.Event for GPU-accurate timing (not time.time()).

Requirements:
    pip install torch ultralytics onnxruntime-gpu tensorrt pycuda opencv-python-headless

Usage:
    python scripts/04_benchmark_latency.py [--image path/to/test.jpg] [--n-warmup 50] [--n-runs 200]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(img_path: str, size: int = 640) -> np.ndarray:
    img = cv2.imread(img_path)
    if img is None:
        # Create a dummy image if no test image provided
        img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (size, size))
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
        if model_name == "yolov8n":
            _cache[key] = YOLO("models/weights/yolov8n.pt")
        else:
            _cache[key] = RTDETR("models/weights/rtdetr-l.pt")
    return _cache[key]


def get_onnx_session(model_name: str):
    import onnxruntime as ort
    key = f"onnx_{model_name}"
    if key not in _cache:
        path = f"models/exported/{model_name}.onnx"
        _cache[key] = ort.InferenceSession(
            path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
    return _cache[key]


def get_trt_context(model_name: str):
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa

    key = f"trt_{model_name}"
    if key not in _cache:
        suffix = "yolov8n" if model_name == "yolov8n" else "rtdetr-l"
        engine_path = f"models/exported/{suffix}_fp16.engine"
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            engine = runtime.deserialize_cuda_engine(f.read())
        context = engine.create_execution_context()
        stream = cuda.Stream()
        bindings, host_ins, host_outs = [], [], []
        for i in range(engine.num_bindings):
            shape = tuple(engine.get_binding_shape(i))
            dtype = trt.nptype(engine.get_binding_dtype(i))
            dev = cuda.mem_alloc(int(np.prod(shape)) * np.dtype(dtype).itemsize)
            bindings.append(int(dev))
            host = cuda.pagelocked_empty(shape, dtype)
            (host_ins if engine.binding_is_input(i) else host_outs).append(host)
        _cache[key] = (engine, context, bindings, host_ins, host_outs, stream)
    return _cache[key]


# ---------------------------------------------------------------------------
# Single-run inference calls (return None — timing is external)
# ---------------------------------------------------------------------------

def infer_pytorch(model, blob: np.ndarray):
    img_tensor = torch.from_numpy(blob)
    if torch.cuda.is_available():
        img_tensor = img_tensor.cuda()
    _ = model.predict(img_tensor, verbose=False)


def infer_onnx(sess, blob: np.ndarray):
    input_name = sess.get_inputs()[0].name
    _ = sess.run(None, {input_name: blob})


def infer_tensorrt(ctx_tuple, blob: np.ndarray):
    import pycuda.driver as cuda
    engine, context, bindings, host_ins, host_outs, stream = ctx_tuple
    np.copyto(host_ins[0], blob.ravel())
    cuda.memcpy_htod_async(bindings[0], host_ins[0], stream)
    context.execute_async_v2(bindings=list(bindings), stream_handle=stream.handle)
    for i, ho in enumerate(host_outs):
        cuda.memcpy_dtoh_async(ho, bindings[1 + i], stream)
    stream.synchronize()


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------

def benchmark(fn, args: tuple, n_warmup: int, n_runs: int) -> dict:
    """Run fn(*args), measure latency with torch.cuda.Event."""
    # Warmup
    for _ in range(n_warmup):
        fn(*args)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    latencies = []
    for _ in range(n_runs):
        if torch.cuda.is_available():
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            fn(*args)
            end_event.record()
            torch.cuda.synchronize()
            latencies.append(start_event.elapsed_time(end_event))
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
    parser.add_argument("--image", default=None, help="Test image path (uses random if omitted)")
    parser.add_argument("--models", nargs="+", default=["yolov8n", "rtdetr-l"])
    parser.add_argument("--backends", nargs="+", default=["pytorch", "onnx", "tensorrt"])
    parser.add_argument("--n-warmup", type=int, default=50)
    parser.add_argument("--n-runs", type=int, default=200)
    parser.add_argument("--output", default="evaluation/results/latency_results.json")
    args = parser.parse_args()

    blob = preprocess(args.image or "", size=640)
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
                    sess = get_onnx_session(model_name)
                    stats = benchmark(infer_onnx, (sess, blob), args.n_warmup, args.n_runs)
                elif backend == "tensorrt":
                    ctx = get_trt_context(model_name)
                    stats = benchmark(infer_tensorrt, (ctx, blob), args.n_warmup, args.n_runs)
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

    # Print speedup summary vs PyTorch baseline
    print("\n--- Speedup vs PyTorch baseline ---")
    for model_name in args.models:
        baseline_key = f"{model_name}/pytorch"
        if baseline_key in all_results and "mean_ms" in all_results[baseline_key]:
            baseline_ms = all_results[baseline_key]["mean_ms"]
            for backend in ["onnx", "tensorrt"]:
                cmp_key = f"{model_name}/{backend}"
                if cmp_key in all_results and "mean_ms" in all_results[cmp_key]:
                    speedup = baseline_ms / all_results[cmp_key]["mean_ms"]
                    print(f"  {model_name} {backend}: {speedup:.2f}x speedup over pytorch")


if __name__ == "__main__":
    main()
