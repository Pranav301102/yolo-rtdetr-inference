"use client";
import { useState } from "react";
import { api } from "@/lib/api";
import type { BenchmarkEntry } from "@/lib/types";
import FileUpload from "@/components/FileUpload";
import BenchmarkChart from "@/components/BenchmarkChart";

const ALL_MODELS = ["yolov8n", "rtdetr-l"];
const ALL_BACKENDS = ["pytorch", "onnx", "tensorrt", "torchscript"];

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = reader.result as string;
      // Strip the data URL prefix (e.g. "data:image/jpeg;base64,")
      resolve(result.split(",")[1]);
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

export default function BenchmarkPage() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [selectedModels, setSelectedModels] = useState<string[]>(["yolov8n", "rtdetr-l"]);
  const [selectedBackends, setSelectedBackends] = useState<string[]>(["pytorch", "onnx", "tensorrt"]);
  const [nRuns, setNRuns] = useState(20);
  const [results, setResults] = useState<BenchmarkEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const toggleItem = (
    item: string,
    selected: string[],
    setSelected: (v: string[]) => void
  ) => {
    setSelected(
      selected.includes(item) ? selected.filter((x) => x !== item) : [...selected, item]
    );
  };

  const handleFile = (f: File) => {
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResults([]);
    setError(null);
  };

  const runBenchmark = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const b64 = await fileToBase64(file);
      const resp = await api.benchmark(b64, selectedModels, selectedBackends, nRuns, 0.25, 0.45);
      setResults(resp.results);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">Inference Benchmark</h1>
        <p className="text-sm text-gray-500 mt-1">
          Compare latency and FPS across model and backend combinations.
        </p>
      </div>

      {/* Upload */}
      <section className="bg-white rounded-lg border border-gray-200 p-5 space-y-4 shadow-sm">
        <h2 className="text-sm font-semibold text-gray-700">1. Upload Image</h2>
        <FileUpload onFile={handleFile} label="Drop a benchmark image here" />
        {previewUrl && (
          <img src={previewUrl} alt="Preview" className="max-h-40 rounded border border-gray-200" />
        )}
      </section>

      {/* Configure */}
      <section className="bg-white rounded-lg border border-gray-200 p-5 space-y-4 shadow-sm">
        <h2 className="text-sm font-semibold text-gray-700">2. Select Combinations</h2>

        <div className="flex gap-6">
          <div>
            <p className="text-xs font-medium text-gray-600 mb-2">Models</p>
            {ALL_MODELS.map((m) => (
              <label key={m} className="flex items-center gap-2 text-sm mb-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={selectedModels.includes(m)}
                  onChange={() => toggleItem(m, selectedModels, setSelectedModels)}
                  className="accent-blue-500"
                />
                {m}
              </label>
            ))}
          </div>
          <div>
            <p className="text-xs font-medium text-gray-600 mb-2">Backends</p>
            {ALL_BACKENDS.map((b) => (
              <label key={b} className="flex items-center gap-2 text-sm mb-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={selectedBackends.includes(b)}
                  onChange={() => toggleItem(b, selectedBackends, setSelectedBackends)}
                  className="accent-blue-500"
                />
                {b}
              </label>
            ))}
          </div>
          <div>
            <p className="text-xs font-medium text-gray-600 mb-2">Runs per combination</p>
            <input
              type="number" min={5} max={200}
              value={nRuns}
              onChange={(e) => setNRuns(Number(e.target.value))}
              className="border border-gray-300 rounded px-2 py-1 text-sm w-20"
            />
          </div>
        </div>
      </section>

      <button
        onClick={runBenchmark}
        disabled={!file || loading || selectedModels.length === 0 || selectedBackends.length === 0}
        className="w-full py-3 bg-indigo-600 hover:bg-indigo-700 disabled:bg-gray-300 text-white font-semibold rounded-lg transition-colors"
      >
        {loading ? "Benchmarking..." : "Run Benchmark"}
      </button>

      {error && (
        <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700">
          {error}
        </div>
      )}

      {results.length > 0 && (
        <section className="bg-white rounded-lg border border-gray-200 p-5 shadow-sm">
          <h2 className="text-sm font-semibold text-gray-700 mb-4">Results</h2>
          <BenchmarkChart results={results} />
        </section>
      )}
    </div>
  );
}
