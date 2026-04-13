"""
generate_pseudo_labels.py
Use yolov8n/pytorch predictions as pseudo ground-truth annotations.
Saves a COCO-format JSON that 03_evaluate_map.py can evaluate against.

Strategy: run the reference model (yolov8n pytorch) on a subset of frames
at a higher confidence threshold (0.35) to get clean pseudo-labels.
All other backends are then evaluated against these as "ground truth",
measuring how closely each backend reproduces the reference detections.

Usage:
    python scripts/generate_pseudo_labels.py \
        --images data/frames \
        --output data/annotations/instances_val.json \
        --max-frames 200 \
        --conf 0.35
"""
import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

# Add PyTorch CUDA DLLs to PATH so onnxruntime-gpu can find cuBLAS/cuDNN on Windows.
try:
    import torch
    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if _torch_lib not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
except ImportError:
    pass

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

# COCO category list (1-indexed, matching pycocotools expectation)
CATEGORIES = [{"id": i + 1, "name": name, "supercategory": "object"}
              for i, name in enumerate(COCO_CLASSES)]


def build_coco_gt(images_dir: Path, frame_paths: list[Path], detections_by_path: dict) -> dict:
    """Build COCO-format ground-truth dict."""
    coco = {
        "info": {"description": "Pseudo-labels from yolov8n/pytorch"},
        "categories": CATEGORIES,
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    for img_id, frame_path in enumerate(frame_paths, start=1):
        img = cv2.imread(str(frame_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        coco["images"].append({
            "id": img_id,
            "file_name": frame_path.name,
            "width": w,
            "height": h,
        })
        dets = detections_by_path.get(str(frame_path), [])
        for det in dets:
            x1, y1, bw, bh = det["bbox"]
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": det["class_id"] + 1,  # 1-indexed
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            })
            ann_id += 1
    return coco


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/frames")
    parser.add_argument("--output", default="data/annotations/instances_val.json")
    parser.add_argument("--max-frames", type=int, default=200,
                        help="Max frames to use (uniformly sampled from all frames)")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Confidence threshold for pseudo-label generation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    images_dir = Path(args.images)
    all_frames = sorted(images_dir.glob("frame_*.jpg"))
    if not all_frames:
        raise RuntimeError(f"No frames found in {images_dir}")

    # Uniform sampling
    random.seed(args.seed)
    if len(all_frames) > args.max_frames:
        step = len(all_frames) / args.max_frames
        frame_paths = [all_frames[int(i * step)] for i in range(args.max_frames)]
    else:
        frame_paths = all_frames

    print(f"Using {len(frame_paths)} frames from {images_dir}/")
    print(f"Generating pseudo-labels with yolov8n/pytorch (conf={args.conf})...")

    from ultralytics import YOLO
    model = YOLO("models/weights/yolov8n.pt")

    detections_by_path: dict[str, list] = {}
    total_detections = 0

    for i, frame_path in enumerate(frame_paths):
        result = model.predict(str(frame_path), conf=args.conf, iou=0.45, verbose=False)[0]
        dets = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                dets.append({
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(box.conf[0]),
                    "class_id": int(box.cls[0]),
                })
        detections_by_path[str(frame_path)] = dets
        total_detections += len(dets)
        if (i + 1) % 20 == 0 or i == len(frame_paths) - 1:
            print(f"  [{i+1}/{len(frame_paths)}] {total_detections} detections so far")

    print(f"\nTotal annotations: {total_detections} across {len(frame_paths)} frames")

    # Build and save COCO JSON
    coco_gt = build_coco_gt(images_dir, frame_paths, detections_by_path)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(coco_gt, indent=2))
    print(f"Saved ground-truth annotations to {out_path}")

    # Quick summary
    class_counts: dict[str, int] = {}
    for dets in detections_by_path.values():
        for d in dets:
            name = COCO_CLASSES[d["class_id"]]
            class_counts[name] = class_counts.get(name, 0) + 1
    top = sorted(class_counts.items(), key=lambda x: -x[1])[:10]
    print(f"\nTop detected classes:")
    for name, count in top:
        print(f"  {name}: {count}")

    print(f"\nNext: run evaluation with:")
    print(f"  python scripts/03_evaluate_map.py --gt {args.output} --images {args.images}")


if __name__ == "__main__":
    main()
