"use client";
import { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

const BACKEND_COLORS: Record<string, string> = {
  pytorch: "#6366f1",
  onnx: "#f59e0b",
  tensorrt: "#10b981",
  torchscript: "#ef4444",
};

interface LatencyEntry {
  model: string;
  backend: string;
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
  fps: number;
  n_runs: number;
}

interface MapEntry {
  model: string;
  backend: string;
  AP50_95: number;
  AP50: number;
}

function parseLatency(raw: Record<string, Record<string, number>>): LatencyEntry[] {
  return Object.entries(raw).map(([key, v]) => {
    const [model, backend] = key.split("/");
    return { model, backend, mean_ms: v.mean_ms, p50_ms: v.p50_ms, p95_ms: v.p95_ms, fps: v.fps, n_runs: v.n_runs };
  });
}

function parseMap(raw: Record<string, Record<string, number>>): MapEntry[] {
  return Object.entries(raw).map(([key, v]) => {
    const [model, backend] = key.split("/");
    return { model, backend, AP50_95: v.AP50_95, AP50: v.AP50 };
  });
}

function buildChartRows<T extends { model: string; backend: string }>(
  entries: T[],
  valueKey: keyof T
): Record<string, string | number>[] {
  const models = [...new Set(entries.map((e) => e.model))];
  const backends = [...new Set(entries.map((e) => e.backend))];
  return models.map((model) => {
    const row: Record<string, string | number> = { model };
    for (const backend of backends) {
      const e = entries.find((x) => x.model === model && x.backend === backend);
      if (e) row[backend] = Number((e[valueKey] as number).toFixed(2));
    }
    return row;
  });
}

export default function ResultsPage() {
  const [latency, setLatency] = useState<LatencyEntry[]>([]);
  const [mapData, setMapData] = useState<MapEntry[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      fetch("/data/latency_results.json").then((r) => r.json()),
      fetch("/data/map_results.json").then((r) => r.json()),
    ]).then(([lat, map]) => {
      setLatency(parseLatency(lat));
      setMapData(parseMap(map));
      setLoading(false);
    });
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-48 text-gray-400 text-sm">
        Loading results...
      </div>
    );
  }

  const backends = [...new Set(latency.map((e) => e.backend))];
  const latencyChartData = buildChartRows(latency, "mean_ms");
  const fpsChartData = buildChartRows(latency, "fps");
  const ap5095ChartData = buildChartRows(mapData, "AP50_95");
  const ap50ChartData = buildChartRows(mapData, "AP50");

  return (
    <div className="space-y-10">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">Evaluation Results</h1>
        <p className="text-sm text-gray-500 mt-1">
          Pre-computed results from 100-run latency benchmarks and mAP evaluation on 200 annotated frames (RTX 4060 Laptop GPU).
        </p>
      </div>

      {/* Latency */}
      <section className="bg-white rounded-lg border border-gray-200 p-6 shadow-sm space-y-6">
        <h2 className="text-base font-semibold text-gray-800">Inference Latency</h2>

        <div>
          <h3 className="text-sm font-medium text-gray-600 mb-3">Mean Latency (ms) — lower is better</h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={latencyChartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="model" />
              <YAxis unit=" ms" />
              <Tooltip
                content={({ active, payload, label }) => {
                  if (!active || !payload) return null;
                  return (
                    <div className="bg-white border border-gray-200 rounded p-2 text-xs shadow">
                      <p className="font-bold mb-1">{label}</p>
                      {payload.map((p) => {
                        const e = latency.find((x) => x.model === label && x.backend === p.name);
                        return (
                          <div key={p.name} style={{ color: p.color as string }}>
                            {p.name}: {p.value} ms mean
                            {e && ` | p95 ${e.p95_ms.toFixed(1)} ms`}
                          </div>
                        );
                      })}
                    </div>
                  );
                }}
              />
              <Legend />
              {backends.map((b) => (
                <Bar key={b} dataKey={b} fill={BACKEND_COLORS[b] ?? "#94a3b8"} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div>
          <h3 className="text-sm font-medium text-gray-600 mb-3">Throughput (FPS) — higher is better</h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={fpsChartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="model" />
              <YAxis unit=" fps" />
              <Tooltip formatter={(v: number, n: string) => [`${v} fps`, n]} />
              <Legend />
              {backends.map((b) => (
                <Bar key={b} dataKey={b} fill={BACKEND_COLORS[b] ?? "#94a3b8"} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Latency table */}
        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="bg-gray-100">
                <th className="border border-gray-200 px-3 py-2 text-left">Model</th>
                <th className="border border-gray-200 px-3 py-2 text-left">Backend</th>
                <th className="border border-gray-200 px-3 py-2 text-right">Mean (ms)</th>
                <th className="border border-gray-200 px-3 py-2 text-right">P50 (ms)</th>
                <th className="border border-gray-200 px-3 py-2 text-right">P95 (ms)</th>
                <th className="border border-gray-200 px-3 py-2 text-right">FPS</th>
                <th className="border border-gray-200 px-3 py-2 text-right">vs PyTorch</th>
              </tr>
            </thead>
            <tbody>
              {latency.map((r) => {
                const base = latency.find((x) => x.model === r.model && x.backend === "pytorch");
                const speedup = base ? (base.mean_ms / r.mean_ms).toFixed(2) : "—";
                return (
                  <tr key={`${r.model}/${r.backend}`} className="hover:bg-gray-50">
                    <td className="border border-gray-200 px-3 py-2 font-medium">{r.model}</td>
                    <td className="border border-gray-200 px-3 py-2">
                      <span
                        className="inline-block px-2 py-0.5 rounded text-white text-xs font-medium"
                        style={{ background: BACKEND_COLORS[r.backend] ?? "#94a3b8" }}
                      >
                        {r.backend}
                      </span>
                    </td>
                    <td className="border border-gray-200 px-3 py-2 text-right font-mono">{r.mean_ms.toFixed(1)}</td>
                    <td className="border border-gray-200 px-3 py-2 text-right font-mono">{r.p50_ms.toFixed(1)}</td>
                    <td className="border border-gray-200 px-3 py-2 text-right font-mono">{r.p95_ms.toFixed(1)}</td>
                    <td className="border border-gray-200 px-3 py-2 text-right font-mono font-bold text-blue-600">
                      {r.fps.toFixed(0)}
                    </td>
                    <td className="border border-gray-200 px-3 py-2 text-right font-mono text-green-700 font-bold">
                      {speedup}×
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* mAP */}
      <section className="bg-white rounded-lg border border-gray-200 p-6 shadow-sm space-y-6">
        <div>
          <h2 className="text-base font-semibold text-gray-800">Accuracy (mAP)</h2>
          <p className="text-xs text-gray-500 mt-1">
            Ground truth: pseudo-labels from YOLOv8n/PyTorch at conf=0.35 on 200 uniformly-sampled frames from a traffic video (vehicles: car, truck, bus, train).
          </p>
        </div>

        <div>
          <h3 className="text-sm font-medium text-gray-600 mb-3">AP@0.5:0.95 — higher is better</h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={ap5095ChartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="model" />
              <YAxis domain={[0, 1.05]} />
              <Tooltip formatter={(v: number, n: string) => [v.toFixed(3), n]} />
              <Legend />
              {backends.map((b) => (
                <Bar key={b} dataKey={b} fill={BACKEND_COLORS[b] ?? "#94a3b8"} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div>
          <h3 className="text-sm font-medium text-gray-600 mb-3">AP@0.5 — higher is better</h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={ap50ChartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="model" />
              <YAxis domain={[0, 1.05]} />
              <Tooltip formatter={(v: number, n: string) => [v.toFixed(3), n]} />
              <Legend />
              {backends.map((b) => (
                <Bar key={b} dataKey={b} fill={BACKEND_COLORS[b] ?? "#94a3b8"} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* mAP table */}
        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="bg-gray-100">
                <th className="border border-gray-200 px-3 py-2 text-left">Model</th>
                <th className="border border-gray-200 px-3 py-2 text-left">Backend</th>
                <th className="border border-gray-200 px-3 py-2 text-right">AP@0.5:0.95</th>
                <th className="border border-gray-200 px-3 py-2 text-right">AP@0.5</th>
              </tr>
            </thead>
            <tbody>
              {mapData.map((r) => (
                <tr key={`${r.model}/${r.backend}`} className="hover:bg-gray-50">
                  <td className="border border-gray-200 px-3 py-2 font-medium">{r.model}</td>
                  <td className="border border-gray-200 px-3 py-2">
                    <span
                      className="inline-block px-2 py-0.5 rounded text-white text-xs font-medium"
                      style={{ background: BACKEND_COLORS[r.backend] ?? "#94a3b8" }}
                    >
                      {r.backend}
                    </span>
                  </td>
                  <td className="border border-gray-200 px-3 py-2 text-right font-mono font-bold text-blue-600">
                    {r.AP50_95.toFixed(3)}
                  </td>
                  <td className="border border-gray-200 px-3 py-2 text-right font-mono">
                    {r.AP50.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
