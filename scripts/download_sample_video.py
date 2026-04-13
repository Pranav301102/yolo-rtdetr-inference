"""
download_sample_video.py
Downloads a public-domain sample video and extracts frames using OpenCV.
No ffmpeg required.

Usage:
    python scripts/download_sample_video.py
"""
import sys
import urllib.request
from pathlib import Path

import cv2

VIDEO_URL = "https://www.pexels.com/download/video/854947/"  # fallback, try multiple
VIDEO_PATH = Path("data/raw/videos/sample.mp4")
FRAMES_DIR = Path("data/frames")
FPS_TARGET = 2.0   # extract 2 frames per second


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[skip] {dest} already exists ({dest.stat().st_size // 1024} KB)")
        return
    print(f"Downloading {url} ...")
    total = [0]

    def reporthook(count, block_size, total_size):
        downloaded = count * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 // total_size)
            mb = downloaded / 1_048_576
            sys.stdout.write(f"\r  {pct:3d}%  {mb:.1f} MB")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, reporthook)
    print(f"\nSaved to {dest} ({dest.stat().st_size // 1024} KB)")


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
    print(f"Video: {total_frames} frames @ {src_fps:.1f} fps  ({w}×{h})")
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
    print(f"Saved {len(saved)} frames to {out_dir}")
    return saved


if __name__ == "__main__":
    download(VIDEO_URL, VIDEO_PATH)
    frames = extract_frames(VIDEO_PATH, FRAMES_DIR, FPS_TARGET)
    print(f"\nDone. {len(frames)} frames ready in {FRAMES_DIR}/")
    print(f"First frame: {frames[0]}")
    print(f"\nNext step: run annotation or pseudo-label generation:")
    print(f"  python scripts/generate_pseudo_labels.py")
