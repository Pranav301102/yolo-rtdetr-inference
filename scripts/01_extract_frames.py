"""
01_extract_frames.py
Extract frames from a video file using ffmpeg.

Usage:
    python scripts/01_extract_frames.py --video data/raw/videos/clip.mp4 --fps 1
    python scripts/01_extract_frames.py --video data/raw/videos/clip.mp4 --scene-change 0.3
"""
import argparse
import subprocess
import sys
from pathlib import Path


def extract_by_fps(video_path: Path, output_dir: Path, fps: float) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(output_dir / "frame_%05d.jpg")
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-q:v", "2",
        pattern,
        "-y",
    ]
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        sys.exit(1)
    frames = list(output_dir.glob("frame_*.jpg"))
    print(f"Extracted {len(frames)} frames to {output_dir}")
    return len(frames)


def extract_by_scene_change(video_path: Path, output_dir: Path, threshold: float) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(output_dir / "frame_%05d.jpg")
    # select frames where scene change score exceeds threshold
    vf = f"select='gt(scene\\,{threshold})',showinfo"
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", vf,
        "-vsync", "vfr",
        "-q:v", "2",
        pattern,
        "-y",
    ]
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        sys.exit(1)
    frames = list(output_dir.glob("frame_*.jpg"))
    print(f"Extracted {len(frames)} scene-change frames to {output_dir}")
    return len(frames)


def main():
    parser = argparse.ArgumentParser(description="Extract frames from video")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--output", default="data/frames", help="Output directory for frames")
    parser.add_argument("--fps", type=float, default=None, help="Frames per second to extract (e.g. 1)")
    parser.add_argument("--scene-change", type=float, default=None,
                        help="Scene change threshold 0-1 (e.g. 0.3). Mutually exclusive with --fps")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: video file not found: {video_path}")
        sys.exit(1)

    output_dir = Path(args.output)

    if args.fps is not None and args.scene_change is not None:
        print("Error: specify only one of --fps or --scene-change")
        sys.exit(1)

    if args.fps is not None:
        extract_by_fps(video_path, output_dir, args.fps)
    elif args.scene_change is not None:
        extract_by_scene_change(video_path, output_dir, args.scene_change)
    else:
        # Default: 1 fps
        print("No extraction mode specified, defaulting to --fps 1")
        extract_by_fps(video_path, output_dir, fps=1.0)


if __name__ == "__main__":
    main()
