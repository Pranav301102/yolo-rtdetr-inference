"use client";
import { useState, useCallback } from "react";
import { api } from "@/lib/api";
import type { DetectionResponse, VideoDetectionResponse } from "@/lib/types";

type DetectionState = "idle" | "uploading" | "inferring" | "done" | "error";

export function useDetection() {
  const [state, setState] = useState<DetectionState>("idle");
  const [imageResult, setImageResult] = useState<DetectionResponse | null>(null);
  const [videoResult, setVideoResult] = useState<VideoDetectionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const submitImage = useCallback(
    async (
      file: File,
      modelId: string,
      backend: string,
      confidence: number,
      iou: number
    ) => {
      setState("uploading");
      setError(null);
      setImageResult(null);
      setVideoResult(null);
      try {
        setState("inferring");
        const result = await api.detectImage(file, modelId, backend, confidence, iou);
        setImageResult(result);
        setState("done");
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        setState("error");
      }
    },
    []
  );

  const submitVideo = useCallback(
    async (
      file: File,
      modelId: string,
      backend: string,
      confidence: number,
      iou: number,
      sampleRate: number
    ) => {
      setState("uploading");
      setError(null);
      setImageResult(null);
      setVideoResult(null);
      try {
        setState("inferring");
        const result = await api.detectVideo(file, modelId, backend, confidence, iou, sampleRate);
        setVideoResult(result);
        setState("done");
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        setState("error");
      }
    },
    []
  );

  const reset = useCallback(() => {
    setState("idle");
    setImageResult(null);
    setVideoResult(null);
    setError(null);
  }, []);

  return { state, imageResult, videoResult, error, submitImage, submitVideo, reset };
}
