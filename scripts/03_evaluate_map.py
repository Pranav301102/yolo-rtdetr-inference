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
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# ---------------------------------------------------------------------------
# Postprocessing helpers
# ---------------------------------------------------------------------------

def postprocess_yolov8_onnx(outputs: list, conf_thresh: float, iou_thresh: float,
                              orig_w: int, orig_h: int) -> list[dict]:
    """
    YOLOv8 ONNX raw output: [1, 84, 8400]
    Rows 0-3: cx, cy, w, h (normalized to input size 640x640)
    Rows 4-83: class scores
    Returns list of {bbox:[x1,y1,w,h], score, class_id} in original image coords.
    """
    pred = outputs[0][0]  # [84, 8400]
    cx, cy, w, h = pred[0], pred[1], pred[2], pred[3]
    class_scores = pred[4:]  # [80, 8400]
    class_ids = np.argmax(class_scores, axis=0)
    confidences = class_scores[class_ids, np.arange(class_scores.shape[1])]

    mask = confidences > conf_thresh
    cx, cy, w, h = cx[mask], cy[mask], w[mask], h[mask]
    confidences, class_ids = confidences[mask], class_ids[mask]

    # Convert normalized [0,1] relative to 640x640 → pixel coords relative to 640x640
    INPUT_SIZE = 640
    scale_x = orig_w / INPUT_SIZE
    scale_y = orig_h / INPUT_SIZE
    x1 = (cx - w / 2) * scale_x
    y1 = (cy - h / 2) * scale_y
    bw = w * scale_x
    bh = h * scale_y

    # Apply NMS
    boxes_cv = np.stack([x1, y1, bw, bh], axis=1).tolist()
    scores_cv = confidences.tolist()
    indices = cv2.dnn.NMSBoxes(boxes_cv, scores_cv, conf_thresh, iou_thresh)
    if len(indices) == 0:
        return []
    indices = indices.flatten()
    results = []
    for i in indices:
        results.append({
            "bbox": [float(x1[i]), float(y1[i]), float(bw[i]), float(bh[i])],
            "score": float(confidences[i]),
            "class_id": int(class_ids[i]),
        })
    return results


def postprocess_rtdetr_onnx(outputs: list, conf_thresh: float,
                              orig_w: int, orig_h: int) -> list[dict]:
    """
    RT-DETR ONNX output: boxes [1,300,4] (cx,cy,w,h normalized), scores [1,300,80]
    """
    boxes = outputs[0][0]   # [300, 4] normalized cxcywh
    scores = outputs[1][0]  # [300, 80]
    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(len(scores)), class_ids]

    mask = confidences > conf_thresh
    boxes, class_ids, confidences = boxes[mask], class_ids[mask], confidences[mask]

    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = (cx - w / 2) * orig_w
    y1 = (cy - h / 2) * orig_h
    bw = w * orig_w
    bh = h * orig_h

    results = []
    for i in range(len(boxes)):
        results.append({
            "bbox": [float(x1[i]), float(y1[i]), float(bw[i]), float(bh[i])],
            "score": float(confidences[i]),
            "class_id": int(class_ids[i]),
        })
    return results


# ---------------------------------------------------------------------------
# Inference wrappers
# ---------------------------------------------------------------------------

def run_pytorch(model_name: str, image_path: Path, conf: float, iou: float) -> list[dict]:
    from ultralytics import YOLO, RTDETR
    if model_name == "yolov8n":
        model = _get_model_cache(model_name, lambda: YOLO("models/weights/yolov8n.pt"))
    else:
        model = _get_model_cache(model_name, lambda: RTDETR("models/weights/rtdetr-l.pt"))

    result = model.predict(str(image_path), conf=conf, iou=iou, verbose=False)[0]
    img = cv2.imread(str(image_path))
    orig_h, orig_w = img.shape[:2]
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


def run_onnx(model_name: str, image_path: Path, conf: float, iou: float) -> list[dict]:
    import onnxruntime as ort
    onnx_file = "models/exported/yolov8n.onnx" if model_name == "yolov8n" else "models/exported/rtdetr-l.onnx"
    sess = _get_model_cache(f"onnx_{model_name}", lambda: ort.InferenceSession(
        onnx_file, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    ))
    img = cv2.imread(str(image_path))
    orig_h, orig_w = img.shape[:2]
    blob = _preprocess(img)
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: blob})

    if model_name == "yolov8n":
        return postprocess_yolov8_onnx(outputs, conf, iou, orig_w, orig_h)
    else:
        return postprocess_rtdetr_onnx(outputs, conf, orig_w, orig_h)


def run_tensorrt(model_name: str, image_path: Path, conf: float, iou: float) -> list[dict]:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa

    engine_file = ("models/exported/yolov8n_fp16.engine"
                   if model_name == "yolov8n"
                   else "models/exported/rtdetr-l_fp16.engine")

    trt_ctx = _get_model_cache(f"trt_{model_name}", lambda: _load_trt_engine(engine_file))
    engine, context, bindings, host_inputs, host_outputs, stream = trt_ctx

    img = cv2.imread(str(image_path))
    orig_h, orig_w = img.shape[:2]
    blob = _preprocess(img)

    np.copyto(host_inputs[0], blob.ravel())
    cuda.memcpy_htod_async(bindings[0], host_inputs[0], stream)
    context.execute_async_v2(bindings=list(bindings), stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(host_outputs[0], bindings[1], stream)
    stream.synchronize()

    raw = host_outputs[0].reshape(engine.get_binding_shape(1))
    if model_name == "yolov8n":
        return postprocess_yolov8_onnx([raw[np.newaxis]], conf, iou, orig_w, orig_h)
    else:
        # RT-DETR TRT has two outputs; need second output too
        cuda.memcpy_dtoh_async(host_outputs[1], bindings[2], stream)
        stream.synchronize()
        raw2 = host_outputs[1].reshape(engine.get_binding_shape(2))
        return postprocess_rtdetr_onnx([raw[np.newaxis], raw2[np.newaxis]], conf, orig_w, orig_h)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

_model_cache: dict = {}


def _get_model_cache(key: str, factory):
    if key not in _model_cache:
        _model_cache[key] = factory()
    return _model_cache[key]


def _preprocess(img: np.ndarray, size: int = 640) -> np.ndarray:
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (size, size))
    blob = img_resized.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis]  # [1,3,H,W]
    return np.ascontiguousarray(blob)


def _load_trt_engine(engine_path: str):
    import tensorrt as trt
    import pycuda.driver as cuda

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()
    stream = cuda.Stream()

    bindings, host_inputs, host_outputs = [], [], []
    for i in range(engine.num_bindings):
        shape = tuple(engine.get_binding_shape(i))
        dtype = trt.nptype(engine.get_binding_dtype(i))
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        dev_mem = cuda.mem_alloc(nbytes)
        bindings.append(int(dev_mem))
        host_mem = cuda.pagelocked_empty(shape, dtype)
        if engine.binding_is_input(i):
            host_inputs.append(host_mem)
        else:
            host_outputs.append(host_mem)
    return engine, context, bindings, host_inputs, host_outputs, stream


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

INFERENCE_FNS = {
    "pytorch": run_pytorch,
    "onnx": run_onnx,
    "tensorrt": run_tensorrt,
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

        inference_fn = INFERENCE_FNS[backend]
        detections = inference_fn(model_name, image_path, conf, iou)

        for det in detections:
            # COCO result format: category_id is 1-indexed
            results.append({
                "image_id": img_id,
                "category_id": det["class_id"] + 1,
                "bbox": det["bbox"],   # [x, y, w, h] absolute pixels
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
    parser.add_argument("--gt", default="data/annotations/instances_val.json",
                        help="Ground-truth COCO annotation JSON")
    parser.add_argument("--images", default="data/frames",
                        help="Directory containing val images")
    parser.add_argument("--models", nargs="+", default=["yolov8n", "rtdetr-l"])
    parser.add_argument("--backends", nargs="+", default=["pytorch", "onnx", "tensorrt"])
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
