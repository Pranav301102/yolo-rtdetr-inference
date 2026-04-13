"use client";
import { useEffect, useRef } from "react";
import type { BoundingBox } from "@/lib/types";

// Distinct colors per class (cycles through palette)
const PALETTE = [
  "#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4",
  "#3b82f6", "#8b5cf6", "#ec4899", "#14b8a6", "#f59e0b",
];

interface Props {
  imageSrc: string;
  detections: BoundingBox[];
  naturalWidth: number;
  naturalHeight: number;
}

export default function DetectionCanvas({
  imageSrc,
  detections,
  naturalWidth,
  naturalHeight,
}: Props) {
  const imgRef = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const drawBoxes = () => {
    const img = imgRef.current;
    const canvas = canvasRef.current;
    if (!img || !canvas) return;

    const renderedW = img.clientWidth;
    const renderedH = img.clientHeight;
    canvas.width = renderedW;
    canvas.height = renderedH;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, renderedW, renderedH);

    const scaleX = renderedW / naturalWidth;
    const scaleY = renderedH / naturalHeight;

    for (const det of detections) {
      const color = PALETTE[det.class_id % PALETTE.length];
      const x = det.x1 * scaleX;
      const y = det.y1 * scaleY;
      const w = det.width * scaleX;
      const h = det.height * scaleY;

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);

      const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%`;
      ctx.font = "bold 12px sans-serif";
      const textWidth = ctx.measureText(label).width;
      const textHeight = 16;

      ctx.fillStyle = color;
      ctx.fillRect(x, y - textHeight, textWidth + 6, textHeight);

      ctx.fillStyle = "#fff";
      ctx.fillText(label, x + 3, y - 3);
    }
  };

  useEffect(() => {
    drawBoxes();
  }, [detections, imageSrc, naturalWidth, naturalHeight]);

  return (
    <div className="relative inline-block max-w-full">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        ref={imgRef}
        src={imageSrc}
        alt="Detection result"
        className="max-w-full rounded"
        onLoad={drawBoxes}
      />
      <canvas
        ref={canvasRef}
        className="absolute inset-0 pointer-events-none"
      />
    </div>
  );
}
