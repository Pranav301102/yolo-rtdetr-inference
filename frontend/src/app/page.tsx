"use client";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { ModelInfo } from "@/lib/types";
import { useDetection } from "@/hooks/useDetection";
import FileUpload from "@/components/FileUpload";
import ModelSelector from "@/components/ModelSelector";
import DetectionCanvas from "@/components/DetectionCanvas";
import MetricsCard from "@/components/MetricsCard";

export default function Home() {
  const [availableModels, setAvailableModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState("yolov8n");
  const [selectedBackend, setSelectedBackend] = useState("tensorrt");
  const [confidence, setConfidence] = useState(0.25);
  const [iou, setIou] = useState(0.45);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [currentFile, setCurrentFile] = useState<File | null>(null);
  const [isVideo, setIsVideo] = useState(false);

  const { state, imageResult, videoResult, error, submitImage, submitVideo, reset } =
    useDetection();

  // Load available models from API on mount
  useEffect(() => {
    api.listModels().then(setAvailableModels).catch(() => {});
  }, []);

  const uniqueModels = [...new Set(availableModels.map((m) => m.model_id))];
  const uniqueBackends = [...new Set(availableModels.map((m) => m.backend))];

  const handleFile = (file: File) => {
    reset();
    setCurrentFile(file);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    setIsVideo(file.type.startsWith("video/"));
  };

  const handleSubmit = () => {
    if (!currentFile) return;
    if (isVideo) {
      submitVideo(currentFile, selectedModel, selectedBackend, confidence, iou, 5);
    } else {
      submitImage(currentFile, selectedModel, selectedBackend, confidence, iou);
    }
  };

  const isLoading = state === "uploading" || state === "inferring";

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">Object Detection</h1>
        <p className="text-sm text-gray-500 mt-1">
          Upload an image or video, select a model and backend, then run inference.
        </p>
      </div>

      {/* Upload */}
      <section className="bg-white rounded-lg border border-gray-200 p-5 space-y-4 shadow-sm">
        <h2 className="text-sm font-semibold text-gray-700">1. Upload Media</h2>
        <FileUpload
          onFile={handleFile}
          accept={{
            "image/*": [".jpg", ".jpeg", ".png", ".webp"],
            "video/*": [".mp4", ".avi", ".mov"],
          }}
          label="Drop an image or video here, or click to select"
        />
        {previewUrl && !isVideo && (
          <img src={previewUrl} alt="Preview" className="max-h-48 rounded border border-gray-200" />
        )}
        {previewUrl && isVideo && (
          <video src={previewUrl} controls className="max-h-48 rounded border border-gray-200" />
        )}
      </section>

      {/* Model selection */}
      <section className="bg-white rounded-lg border border-gray-200 p-5 space-y-4 shadow-sm">
        <h2 className="text-sm font-semibold text-gray-700">2. Configure</h2>
        <ModelSelector
          models={uniqueModels.length > 0 ? uniqueModels : ["yolov8n", "rtdetr-l"]}
          backends={uniqueBackends.length > 0 ? uniqueBackends : ["pytorch", "onnx", "tensorrt", "torchscript"]}
          selectedModel={selectedModel}
          selectedBackend={selectedBackend}
          onModelChange={setSelectedModel}
          onBackendChange={setSelectedBackend}
          confidence={confidence}
          iou={iou}
          onConfidenceChange={setConfidence}
          onIouChange={setIou}
        />
      </section>

      {/* Run */}
      <button
        onClick={handleSubmit}
        disabled={!currentFile || isLoading}
        className="w-full py-3 bg-blue-600 hover:bg-blue-700 disabled:bg-gray-300 text-white font-semibold rounded-lg transition-colors"
      >
        {isLoading ? (state === "uploading" ? "Uploading..." : "Running inference...") : "Run Detection"}
      </button>

      {/* Error */}
      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700">
          {error}
        </div>
      )}

      {/* Image results */}
      {imageResult && previewUrl && (
        <section className="space-y-4">
          <h2 className="text-sm font-semibold text-gray-700">3. Results</h2>
          <MetricsCard result={imageResult} />
          <DetectionCanvas
            imageSrc={previewUrl}
            detections={imageResult.detections}
            naturalWidth={imageResult.image_width}
            naturalHeight={imageResult.image_height}
          />
        </section>
      )}

      {/* Video results */}
      {videoResult && (
        <section className="space-y-4">
          <h2 className="text-sm font-semibold text-gray-700">3. Video Results</h2>
          <div className="bg-white rounded-lg border border-gray-200 p-4 shadow-sm text-sm">
            <div className="grid grid-cols-3 gap-4">
              <div>
                <span className="text-gray-500">Frames processed</span>
                <div className="font-bold text-lg">{videoResult.total_frames_processed}</div>
              </div>
              <div>
                <span className="text-gray-500">Avg inference</span>
                <div className="font-bold text-lg text-green-600">
                  {videoResult.avg_inference_time_ms.toFixed(1)} ms
                </div>
              </div>
              <div>
                <span className="text-gray-500">Total time</span>
                <div className="font-bold text-lg">
                  {(videoResult.total_processing_time_ms / 1000).toFixed(1)} s
                </div>
              </div>
            </div>
          </div>
          <div className="space-y-2 max-h-72 overflow-y-auto">
            {videoResult.frames.slice(0, 10).map((f) => (
              <div key={f.frame_idx} className="flex items-center gap-3 text-xs bg-white border border-gray-200 rounded px-3 py-2">
                <span className="font-mono text-gray-500 w-20">t={f.timestamp_s}s</span>
                <span className="font-mono text-blue-600">{f.inference_time_ms.toFixed(1)} ms</span>
                <span className="text-gray-700">{f.detections.length} detections</span>
                <span className="text-gray-400 truncate">
                  {f.detections.slice(0, 3).map((d) => d.class_name).join(", ")}
                  {f.detections.length > 3 && "..."}
                </span>
              </div>
            ))}
            {videoResult.frames.length > 10 && (
              <p className="text-xs text-gray-400 text-center">
                +{videoResult.frames.length - 10} more frames
              </p>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
