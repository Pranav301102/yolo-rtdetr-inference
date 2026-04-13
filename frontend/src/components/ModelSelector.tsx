"use client";

interface Props {
  models: string[];
  backends: string[];
  selectedModel: string;
  selectedBackend: string;
  onModelChange: (v: string) => void;
  onBackendChange: (v: string) => void;
  confidence: number;
  iou: number;
  onConfidenceChange: (v: number) => void;
  onIouChange: (v: number) => void;
}

export default function ModelSelector({
  models,
  backends,
  selectedModel,
  selectedBackend,
  onModelChange,
  onBackendChange,
  confidence,
  iou,
  onConfidenceChange,
  onIouChange,
}: Props) {
  return (
    <div className="grid grid-cols-2 gap-4">
      <div>
        <label className="block text-sm font-medium text-gray-700 mb-1">Model</label>
        <select
          value={selectedModel}
          onChange={(e) => onModelChange(e.target.value)}
          className="w-full border border-gray-300 rounded-md px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
        >
          {models.map((m) => (
            <option key={m} value={m}>{m}</option>
          ))}
        </select>
      </div>

      <div>
        <label className="block text-sm font-medium text-gray-700 mb-1">Backend</label>
        <select
          value={selectedBackend}
          onChange={(e) => onBackendChange(e.target.value)}
          className="w-full border border-gray-300 rounded-md px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
        >
          {backends.map((b) => (
            <option key={b} value={b}>{b}</option>
          ))}
        </select>
      </div>

      <div>
        <label className="block text-sm font-medium text-gray-700 mb-1">
          Confidence: {confidence.toFixed(2)}
        </label>
        <input
          type="range" min="0.01" max="0.99" step="0.01"
          value={confidence}
          onChange={(e) => onConfidenceChange(Number(e.target.value))}
          className="w-full accent-blue-500"
        />
      </div>

      <div>
        <label className="block text-sm font-medium text-gray-700 mb-1">
          IoU threshold: {iou.toFixed(2)}
        </label>
        <input
          type="range" min="0.01" max="0.99" step="0.01"
          value={iou}
          onChange={(e) => onIouChange(Number(e.target.value))}
          className="w-full accent-blue-500"
        />
      </div>
    </div>
  );
}
