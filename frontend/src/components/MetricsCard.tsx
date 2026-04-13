"use client";
import type { DetectionResponse } from "@/lib/types";

function latencyColor(ms: number): string {
  if (ms < 20) return "text-green-600";
  if (ms < 50) return "text-yellow-600";
  return "text-red-600";
}

interface Props {
  result: DetectionResponse;
}

export default function MetricsCard({ result }: Props) {
  const totalMs = result.inference_time_ms + result.preprocess_time_ms + result.postprocess_time_ms;
  const fps = totalMs > 0 ? (1000 / result.inference_time_ms).toFixed(1) : "—";

  return (
    <div className="bg-white border border-gray-200 rounded-lg p-4 shadow-sm">
      <h3 className="text-sm font-semibold text-gray-600 mb-3">
        {result.model_id} / {result.backend}
      </h3>
      <div className="grid grid-cols-2 gap-x-6 gap-y-2 text-sm">
        <div>
          <span className="text-gray-500">Inference</span>
          <span className={`ml-2 font-mono font-bold ${latencyColor(result.inference_time_ms)}`}>
            {result.inference_time_ms.toFixed(1)} ms
          </span>
        </div>
        <div>
          <span className="text-gray-500">FPS</span>
          <span className="ml-2 font-mono font-bold text-blue-600">{fps}</span>
        </div>
        <div>
          <span className="text-gray-500">Preprocess</span>
          <span className="ml-2 font-mono text-gray-700">{result.preprocess_time_ms.toFixed(1)} ms</span>
        </div>
        <div>
          <span className="text-gray-500">Postprocess</span>
          <span className="ml-2 font-mono text-gray-700">{result.postprocess_time_ms.toFixed(1)} ms</span>
        </div>
        <div>
          <span className="text-gray-500">Detections</span>
          <span className="ml-2 font-mono font-bold text-gray-900">{result.detections.length}</span>
        </div>
        <div>
          <span className="text-gray-500">Resolution</span>
          <span className="ml-2 font-mono text-gray-700">{result.image_width}×{result.image_height}</span>
        </div>
      </div>
    </div>
  );
}
