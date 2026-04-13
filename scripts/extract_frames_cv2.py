"""
extract_frames_cv2.py
Extract frames from a video using OpenCV (no ffmpeg needed).

Usage:
    python scripts/extract_frames_cv2.py \
        --video data/raw/videos/sample.mp4 \
        --output data/frames \
        --fps 2
"""
import argparse
from pathlib import Path
import cv2


def extract_frames(video_path: Path, out_dir: Path, fps_target: float) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(round(src_fps / fps_target)))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = total_frames / src_fps

    print(f"Video: {total_frames} frames @ {src_fps:.1f} fps  ({w}x{h})  duration={duration_s:.1f}s")
    print(f"Extracting every {frame_interval}th frame (target {fps_target} fps) ...")

    saved: list[Path] = []
    frame_idx = 0
    saved_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            name = out_dir / f"frame_{saved_idx:05d}.jpg"
            cv2.imwrite(str(name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved.append(name)
            saved_idx += 1
        frame_idx += 1

    cap.release()
    print(f"Saved {len(saved)} frames to {out_dir}/")
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default="data/frames")
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()

    frames = extract_frames(Path(args.video), Path(args.output), args.fps)
    print(f"\nDone. {len(frames)} frames ready.")
    if frames:
        print(f"First: {frames[0]}  Last: {frames[-1]}")
