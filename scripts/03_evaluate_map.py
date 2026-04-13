"""
03_evaluate_map.py
Evaluate mAP on the annotated validation set using pycocotools.
Runs all model × backend combinations and prints a comparison table.

Requirements:
    pip install pycocotools ultralytics onnxruntime-gpu opencv-python-headless

Usage:
    python scripts/03_evaluate_map.py \
        --gt data/annotations/instances_val.json \
        --images data/frames \
        [--backends pytorch onnx tensorrt] \
        [--models yolov8n rtdetr-l]
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Add PyTorch CUDA DLLs to PATH so onnxruntime-gpu can find cuBLAS/cuDNN on Windows.
try:
    import torch
    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if _torch_lib not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
except ImportError:
    pass

INPUT_SIZE = 640

# ---------------------------------------------------------------------------
# Postprocessing helpers
# ---------------------------------------------------------------------------

def postprocess_yolov8_onnx(outputs: list, conf_thresh: float, iou_thresh: float,
                              orig_w: int, orig_h: int) -> list[dict]:
    pred = outputs[0][0]  # [84, 8400]
    cx, cy, w, h = pred[0], pred[1], pred[2], pred[3]
    class_scores = pred[4:]
    class_ids = np.argmax(class_scores, axis=0)
    confidences = class_scores[class_ids, np.arange(class_scores.shape[1])]

    mask = confidences > conf_thresh
    if not np.any(mask):
        return []
    cx, cy, w, h = cx[mask], cy[mask], w[mask], h[mask]
    confidences, class_ids = confidences[mask], class_ids[mask]

    scale_x = orig_w / INPUT_SIZE
    scale_y = orig_h / INPUT_SIZE
    x1 = (cx - w / 2) * scale_x
    y1 = (cy - h / 2) * scale_y
    bw = w * scale_x
    bh = h * scale_y

    boxes_cv = np.stack([x1, y1, bw, bh], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(boxes_cv, confidences.tolist(), conf_thresh, iou_thresh)
    if len(indices) == 0:
        return []
    indices = np.array(indices).flatten()
    return [{
        "bbox": [float(x1[i]), float(y1[i]), float(bw[i]), float(bh[i])],
        "score": float(confidences[i]),
        "class_id": int(class_ids[i]),
    } for i in indices]


def postprocess_rtdetr_onnx(outputs: list, conf_thresh: float,
                              orig_w: int, orig_h: int) -> list[dict]:
    """
    Handles both Ultralytics RT-DETR ONNX formats:
      - New (>=8.3): single output [1, 300, 84] — x1y1x2y2 (normalised) + 80 class scores
      - Legacy:      two outputs — boxes [1,300,4] cxcywh (normalised), scores [1,300,80]
    """
    if len(outputs) == 1:
        # Single-tensor [1, 300, 84]: cx, cy, w, h (normalised to orig dims) + 80 scores
        pred = outputs[0][0]  # [300, 84]
        boxes_norm = pred[:, :4]
        scores = pred[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        confidences = scores[np.arange(len(scores)), class_ids]
        mask = confidences > conf_thresh
        if not np.any(mask):
            return []
        boxes_norm = boxes_norm[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]
        cx, cy = boxes_norm[:, 0], boxes_norm[:, 1]
        bw_n, bh_n = boxes_norm[:, 2], boxes_norm[:, 3]
        x1 = (cx - bw_n / 2) * orig_w
        y1 = (cy - bh_n / 2) * orig_h
        bw = bw_n * orig_w
        bh = bh_n * orig_h
    else:
        # Legacy two-tensor format
        boxes = outputs[0][0]   # [300, 4] cxcywh normalised
        scores = outputs[1][0]  # [300, 80]
        class_ids = np.argmax(scores, axis=1)
        confidences = scores[np.arange(len(scores)), class_ids]
        mask = confidences > conf_thresh
        if not np.any(mask):
            return []
        boxes = boxes[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (cx - w / 2) * orig_w
        y1 = (cy - h / 2) * orig_h
        bw = w * orig_w
        bh = h * orig_h

    return [{
        "bbox": [float(x1[i]), float(y1[i]), float(bw[i]), float(bh[i])],
        "score": float(confidences[i]),
        "class_id": int(class_ids[i]),
    } for i in range(len(confidences))]


# ---------------------------------------------------------------------------
# Inference wrappers
# ---------------------------------------------------------------------------

def _get_ort_session(onnx_path: str, use_tensorrt: bool = False):
    import onnxruntime as ort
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
    return ort.InferenceSession(onnx_path, providers=providers)


_model_cache: dict = {}


def _get_model_cache(key: str, factory):
    if key not in _model_cache:
        _model_cache[key] = factory()
    return _model_cache[key]


def run_pytorch(model_name: str, image_path: Path, conf: float, iou: float) -> list[dict]:
    from ultralytics import YOLO, RTDETR
    if model_name == "yolov8n":
        model = _get_model_cache(model_name, lambda: YOLO("models/weights/yolov8n.pt"))
    else:
        model = _get_model_cache(model_name, lambda: RTDETR("models/weights/rtdetr-l.pt"))

    result = model.predict(str(image_path), conf=conf, iou=iou, verbose=False)[0]
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(box.conf[0]),
                "class_id": int(box.cls[0]),
            })
    return detections


def _run_ort(model_name: str, image_path: Path, conf: float, iou: float,
             use_tensorrt: bool) -> list[dict]:
    onnx_file = ("models/exported/yolov8n.onnx"
                 if model_name == "yolov8n"
                 else "models/exported/rtdetr-l.onnx")
    key = f"{'trt' if use_tensorrt else 'onnx'}_{model_name}"
    sess = _get_model_cache(key, lambda: _get_ort_session(onnx_file, use_tensorrt))

    img = cv2.imread(str(image_path))
    orig_h, orig_w = img.shape[:2]
    blob = _preprocess(img)
    outputs = sess.run(None, {sess.get_inputs()[0].name: blob})

    if model_name == "yolov8n":
        return postprocess_yolov8_onnx(outputs, conf, iou, orig_w, orig_h)
    else:
        return postprocess_rtdetr_onnx(outputs, conf, orig_w, orig_h)


def run_onnx(model_name: str, image_path: Path, conf: float, iou: float) -> list[dict]:
    return _run_ort(model_name, image_path, conf, iou, use_tensorrt=False)


def run_tensorrt(model_name: str, image_path: Path, conf: float, iou: float) -> list[dict]:
    return _run_ort(model_name, image_path, conf, iou, use_tensorrt=True)


def _preprocess(img: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (size, size))
    blob = img_resized.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis]
    return np.ascontiguousarray(blob)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_torchscript(model_name: str, image_path: Path, conf: float, iou: float) -> list[dict]:
    import torch
    key = f"ts_{model_name}"
    ts_path = ("models/exported/yolov8n.torchscript"
               if model_name == "yolov8n"
               else "models/exported/rtdetr-l.torchscript")

    if key not in _model_cache:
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
        _model_cache[key] = (m, device)

    model, device = _model_cache[key]
    img = cv2.imread(str(image_path))
    orig_h, orig_w = img.shape[:2]
    blob = _preprocess(img)
    tensor = torch.from_numpy(blob).to(device)
    with torch.no_grad():
        raw = model(tensor)
    if isinstance(raw, (list, tuple)):
        outputs = [r.cpu().numpy() for r in raw]
    else:
        outputs = [raw.cpu().numpy()]

    if model_name == "yolov8n":
        return postprocess_yolov8_onnx(outputs, conf, iou, orig_w, orig_h)
    else:
        return postprocess_rtdetr_onnx(outputs, conf, orig_w, orig_h)


INFERENCE_FNS = {
    "pytorch": run_pytorch,
    "onnx": run_onnx,
    "tensorrt": run_tensorrt,
    "torchscript": run_torchscript,
}


def evaluate(gt_path: str, images_dir: str, model_name: str, backend: str,
             conf: float, iou: float) -> dict:
    coco_gt = COCO(gt_path)
    image_ids = coco_gt.getImgIds()

    results = []
    for img_id in image_ids:
        img_info = coco_gt.loadImgs(img_id)[0]
        image_path = Path(images_dir) / img_info["file_name"]
        if not image_path.exists():
            continue
        detections = INFERENCE_FNS[backend](model_name, image_path, conf, iou)
        for det in detections:
            results.append({
                "image_id": img_id,
                "category_id": det["class_id"] + 1,  # COCO is 1-indexed
                "bbox": det["bbox"],
                "score": det["score"],
            })

    if not results:
        print(f"  WARNING: No detections for {model_name}/{backend}")
        return {"AP50_95": 0.0, "AP50": 0.0}

    coco_dt = coco_gt.loadRes(results)
    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {
        "AP50_95": float(evaluator.stats[0]),
        "AP50": float(evaluator.stats[1]),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate mAP across model/backend combinations")
    parser.add_argument("--gt", default="data/annotations/instances_val.json")
    parser.add_argument("--images", default="data/frames")
    parser.add_argument("--models", nargs="+", default=["yolov8n", "rtdetr-l"])
    parser.add_argument("--backends", nargs="+", default=["pytorch", "onnx", "tensorrt", "torchscript"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--output", default="evaluation/results/map_results.json")
    args = parser.parse_args()

    all_results = {}
    print(f"\n{'Model':<12} {'Backend':<12} {'AP@0.5:0.95':>12} {'AP@0.5':>8}")
    print("-" * 50)

    for model_name in args.models:
        for backend in args.backends:
            key = f"{model_name}/{backend}"
            print(f"Evaluating {key}...", flush=True)
            try:
                metrics = evaluate(args.gt, args.images, model_name, backend, args.conf, args.iou)
                all_results[key] = metrics
                print(f"  {model_name:<12} {backend:<12} {metrics['AP50_95']:>12.4f} {metrics['AP50']:>8.4f}")
            except Exception as e:
                print(f"  ERROR for {key}: {e}")
                all_results[key] = {"error": str(e)}

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
