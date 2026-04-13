"use client";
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
import type { BenchmarkEntry } from "@/lib/types";

const BACKEND_COLORS: Record<string, string> = {
  pytorch: "#6366f1",
  onnx: "#f59e0b",
  tensorrt: "#10b981",
  torchscript: "#ef4444",
};

interface Props {
  results: BenchmarkEntry[];
}

export default function BenchmarkChart({ results }: Props) {
  // Group by model_id, each backend is a bar
  const models = [...new Set(results.map((r) => r.model_id))];
  const backends = [...new Set(results.map((r) => r.backend))];

  // Latency chart data
  const latencyData = models.map((model) => {
    const row: Record<string, string | number> = { model };
    for (const backend of backends) {
      const entry = results.find((r) => r.model_id === model && r.backend === backend);
      if (entry) row[backend] = Number(entry.mean_latency_ms.toFixed(2));
    }
    return row;
  });

  // FPS chart data
  const fpsData = models.map((model) => {
    const row: Record<string, string | number> = { model };
    for (const backend of backends) {
      const entry = results.find((r) => r.model_id === model && r.backend === backend);
      if (entry) row[backend] = Number(entry.fps.toFixed(1));
    }
    return row;
  });

  return (
    <div className="space-y-8">
      {/* Latency comparison */}
      <div>
        <h3 className="text-sm font-semibold text-gray-700 mb-2">Mean Inference Latency (ms) — lower is better</h3>
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={latencyData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="model" />
            <YAxis unit=" ms" />
            <Tooltip
              formatter={(value: number, name: string) => [`${value} ms`, name]}
              content={({ active, payload, label }) => {
                if (!active || !payload) return null;
                const p95Entry = results.find(
                  (r) => r.model_id === label && r.backend === (payload[0]?.name ?? "")
                );
                return (
                  <div className="bg-white border border-gray-200 rounded p-2 text-xs shadow">
                    <p className="font-bold mb-1">{label}</p>
                    {payload.map((p) => {
                      const e = results.find((r) => r.model_id === label && r.backend === p.name);
                      return (
                        <div key={p.name} style={{ color: p.color as string }}>
                          {p.name}: mean {p.value} ms
                          {e && ` | p95 ${e.p95_ms} ms | ${e.fps} FPS`}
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

      {/* FPS comparison */}
      <div>
        <h3 className="text-sm font-semibold text-gray-700 mb-2">Throughput (FPS) — higher is better</h3>
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={fpsData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="model" />
            <YAxis unit=" fps" />
            <Tooltip formatter={(value: number, name: string) => [`${value} fps`, name]} />
            <Legend />
            {backends.map((b) => (
              <Bar key={b} dataKey={b} fill={BACKEND_COLORS[b] ?? "#94a3b8"} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Summary table */}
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
              <th className="border border-gray-200 px-3 py-2 text-right">Detections</th>
            </tr>
          </thead>
          <tbody>
            {results.map((r) => (
              <tr key={`${r.model_id}/${r.backend}`} className="hover:bg-gray-50">
                <td className="border border-gray-200 px-3 py-2 font-medium">{r.model_id}</td>
                <td className="border border-gray-200 px-3 py-2">
                  <span
                    className="inline-block px-2 py-0.5 rounded text-white text-xs font-medium"
                    style={{ background: BACKEND_COLORS[r.backend] ?? "#94a3b8" }}
                  >
                    {r.backend}
                  </span>
                </td>
                <td className="border border-gray-200 px-3 py-2 text-right font-mono">{r.mean_latency_ms}</td>
                <td className="border border-gray-200 px-3 py-2 text-right font-mono">{r.p50_ms}</td>
                <td className="border border-gray-200 px-3 py-2 text-right font-mono">{r.p95_ms}</td>
                <td className="border border-gray-200 px-3 py-2 text-right font-mono font-bold text-blue-600">{r.fps}</td>
                <td className="border border-gray-200 px-3 py-2 text-right font-mono">{r.detections.length}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
