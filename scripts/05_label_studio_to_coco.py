"""
05_label_studio_to_coco.py
Convert Label Studio COCO export to standard pycocotools-compatible format.
Also splits into train/val sets.

Label Studio COCO export quirks this script fixes:
  - bbox values may be in percentage (0-100) instead of absolute pixels
  - image paths contain full Label Studio internal paths
  - category IDs may not start from 1

Usage:
    python scripts/05_label_studio_to_coco.py \
        --input data/annotations/label_studio_export.json \
        --output-dir data/annotations \
        --val-ratio 0.2
"""
import argparse
import json
import random
from pathlib import Path


def normalize_bbox(bbox: list, img_width: int, img_height: int) -> list:
    """Convert bbox to absolute pixel [x, y, w, h] if values look like percentages."""
    x, y, w, h = bbox
    # Heuristic: if all values <= 100 and at least one is a float, treat as percentage
    if max(x, y, w, h) <= 100.0 and isinstance(x, float):
        x = x / 100.0 * img_width
        y = y / 100.0 * img_height
        w = w / 100.0 * img_width
        h = h / 100.0 * img_height
    return [round(x, 2), round(y, 2), round(w, 2), round(h, 2)]


def compute_area(bbox: list) -> float:
    return float(bbox[2] * bbox[3])


def strip_ls_path(file_name: str) -> str:
    """Strip Label Studio's internal prefix like /data/upload/1/ from file names."""
    parts = Path(file_name).parts
    # Keep only the base filename for our local frames directory
    return parts[-1]


def convert(input_path: str, output_dir: str, val_ratio: float, seed: int):
    with open(input_path) as f:
        data = json.load(f)

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    # Normalize category IDs to start from 1
    cat_id_map = {}
    new_categories = []
    for idx, cat in enumerate(categories, start=1):
        cat_id_map[cat["id"]] = idx
        new_categories.append({"id": idx, "name": cat["name"], "supercategory": cat.get("supercategory", "")})

    # Normalize image entries
    img_id_map = {}  # old_id → new_id
    new_images = []
    for idx, img in enumerate(images, start=1):
        img_id_map[img["id"]] = idx
        new_images.append({
            "id": idx,
            "file_name": strip_ls_path(img["file_name"]),
            "width": img["width"],
            "height": img["height"],
        })

    # Normalize annotations
    new_annotations = []
    ann_id = 1
    for ann in annotations:
        img_id = img_id_map.get(ann["image_id"])
        if img_id is None:
            continue
        cat_id = cat_id_map.get(ann["category_id"])
        if cat_id is None:
            continue

        # Find image dimensions for bbox normalization
        img_entry = next((im for im in new_images if im["id"] == img_id), None)
        if img_entry is None:
            continue

        bbox = normalize_bbox(ann["bbox"], img_entry["width"], img_entry["height"])
        # Clip to image bounds
        bbox[0] = max(0.0, bbox[0])
        bbox[1] = max(0.0, bbox[1])
        bbox[2] = min(bbox[2], img_entry["width"] - bbox[0])
        bbox[3] = min(bbox[3], img_entry["height"] - bbox[1])

        if bbox[2] <= 0 or bbox[3] <= 0:
            continue  # skip degenerate boxes

        new_annotations.append({
            "id": ann_id,
            "image_id": img_id,
            "category_id": cat_id,
            "bbox": bbox,
            "area": compute_area(bbox),
            "iscrowd": 0,
        })
        ann_id += 1

    print(f"Total images: {len(new_images)}, annotations: {len(new_annotations)}, categories: {len(new_categories)}")

    # Train/val split
    random.seed(seed)
    all_img_ids = [im["id"] for im in new_images]
    random.shuffle(all_img_ids)
    n_val = max(1, int(len(all_img_ids) * val_ratio))
    val_ids = set(all_img_ids[:n_val])
    train_ids = set(all_img_ids[n_val:])

    def filter_coco(img_ids: set) -> dict:
        imgs = [im for im in new_images if im["id"] in img_ids]
        anns = [an for an in new_annotations if an["image_id"] in img_ids]
        return {
            "images": imgs,
            "annotations": anns,
            "categories": new_categories,
            "info": data.get("info", {}),
        }

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    train_path = output_dir_path / "instances_train.json"
    val_path = output_dir_path / "instances_val.json"

    train_coco = filter_coco(train_ids)
    val_coco = filter_coco(val_ids)

    train_path.write_text(json.dumps(train_coco, indent=2))
    val_path.write_text(json.dumps(val_coco, indent=2))

    print(f"Train: {len(train_coco['images'])} images, {len(train_coco['annotations'])} annotations → {train_path}")
    print(f"Val:   {len(val_coco['images'])} images, {len(val_coco['annotations'])} annotations → {val_path}")

    # Validate: every annotation references a valid image and category
    val_img_ids = {im["id"] for im in val_coco["images"]}
    val_cat_ids = {c["id"] for c in val_coco["categories"]}
    bad_anns = [a for a in val_coco["annotations"]
                if a["image_id"] not in val_img_ids or a["category_id"] not in val_cat_ids]
    if bad_anns:
        print(f"WARNING: {len(bad_anns)} annotations have missing image/category references!")
    else:
        print("Validation check passed: all annotations reference valid images and categories.")


def main():
    parser = argparse.ArgumentParser(description="Convert Label Studio COCO export to pycocotools format")
    parser.add_argument("--input", required=True, help="Label Studio COCO JSON export")
    parser.add_argument("--output-dir", default="data/annotations", help="Output directory")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of data for val set")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split")
    args = parser.parse_args()

    convert(args.input, args.output_dir, args.val_ratio, args.seed)


if __name__ == "__main__":
    main()
