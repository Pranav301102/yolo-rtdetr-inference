import io
import cv2
import numpy as np
from PIL import Image

INPUT_SIZE = 640

# COCO class names (80 classes, 0-indexed)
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


def class_name(class_id: int) -> str:
    if 0 <= class_id < len(COCO_CLASSES):
        return COCO_CLASSES[class_id]
    return f"class_{class_id}"


def decode_image(data: bytes) -> np.ndarray:
    """Decode image bytes to BGR numpy array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        # Try PIL fallback (e.g. for WEBP)
        pil_img = Image.open(io.BytesIO(data)).convert("RGB")
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return img


def preprocess(img: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, int, int]:
    """
    Resize and normalize image for model input.
    Returns: (blob [1,3,H,W] float32), original_width, original_height
    """
    orig_h, orig_w = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (size, size))
    blob = img_resized.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis]
    return np.ascontiguousarray(blob), orig_w, orig_h


def postprocess_yolov8(outputs: list, conf_thresh: float, iou_thresh: float,
                        orig_w: int, orig_h: int) -> list[dict]:
    """
    YOLOv8 ONNX raw output shape: [1, 84, 8400]
    First 4 rows: cx, cy, w, h in 640×640 pixel space.
    Rows 4-83: class probabilities.
    """
    pred = outputs[0]
    if pred.ndim == 3:
        pred = pred[0]  # [84, 8400]

    cx, cy, w, h = pred[0], pred[1], pred[2], pred[3]
    class_scores = pred[4:]  # [80, 8400]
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

    boxes_for_nms = np.stack([x1, y1, bw, bh], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(boxes_for_nms, confidences.tolist(), conf_thresh, iou_thresh)
    if len(indices) == 0:
        return []
    indices = np.array(indices).flatten()

    results = []
    for i in indices:
        rx1, ry1 = float(x1[i]), float(y1[i])
        rw, rh = float(bw[i]), float(bh[i])
        results.append({
            "x1": rx1, "y1": ry1, "x2": rx1 + rw, "y2": ry1 + rh,
            "width": rw, "height": rh,
            "confidence": float(confidences[i]),
            "class_id": int(class_ids[i]),
            "class_name": class_name(int(class_ids[i])),
        })
    return results


def postprocess_rtdetr(outputs: list, conf_thresh: float,
                        orig_w: int, orig_h: int) -> list[dict]:
    """
    RT-DETR ONNX post-processing.

    Supports both export formats from Ultralytics:
      - New (>=8.3): single output [1, 300, 84] where [:,:,:4] = x1y1x2y2 (normalised)
                     and [:,:,4:] = 80 class scores.
      - Legacy:      two outputs — boxes [1,300,4] normalised cxcywh, scores [1,300,80].
    """
    if len(outputs) == 1:
        # Single-tensor format [1, 300, 84]:
        #   [:,:,:4] = cx, cy, w, h  normalised to original image dimensions
        #   [:,:,4:] = 80 class scores
        pred = outputs[0]
        if pred.ndim == 3:
            pred = pred[0]  # [300, 84]
        boxes_norm = pred[:, :4]   # cx, cy, w, h in [0, 1]
        scores = pred[:, 4:]       # [300, 80]
        class_ids = np.argmax(scores, axis=1)
        confidences = scores[np.arange(len(scores)), class_ids]

        mask = confidences > conf_thresh
        if not np.any(mask):
            return []
        boxes_norm = boxes_norm[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        cx, cy = boxes_norm[:, 0], boxes_norm[:, 1]
        bw, bh = boxes_norm[:, 2], boxes_norm[:, 3]
        x1 = (cx - bw / 2) * orig_w
        y1 = (cy - bh / 2) * orig_h
        x2 = (cx + bw / 2) * orig_w
        y2 = (cy + bh / 2) * orig_h
    else:
        # Legacy two-tensor format: boxes [1,300,4] cxcywh, scores [1,300,80]
        boxes = outputs[0]
        scores = outputs[1]
        if boxes.ndim == 3:
            boxes, scores = boxes[0], scores[0]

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
        x2 = x1 + w * orig_w
        y2 = y1 + h * orig_h

    results = []
    for i in range(len(confidences)):
        rx1, ry1, rx2, ry2 = float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])
        results.append({
            "x1": rx1, "y1": ry1, "x2": rx2, "y2": ry2,
            "width": rx2 - rx1, "height": ry2 - ry1,
            "confidence": float(confidences[i]),
            "class_id": int(class_ids[i]),
            "class_name": class_name(int(class_ids[i])),
        })
    return results
