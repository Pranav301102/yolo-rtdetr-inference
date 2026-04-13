import type {
  BenchmarkResponse,
  DetectionResponse,
  HealthResponse,
  ModelInfo,
  VideoDetectionResponse,
} from "./types";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`API error ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health(): Promise<HealthResponse> {
    return fetch(`${API_URL}/health`).then((r) => handleResponse(r));
  },

  listModels(): Promise<ModelInfo[]> {
    return fetch(`${API_URL}/models`).then((r) => handleResponse(r));
  },

  detectImage(
    file: File,
    modelId: string,
    backend: string,
    confidence: number,
    iou: number
  ): Promise<DetectionResponse> {
    const form = new FormData();
    form.append("file", file);
    form.append("model_id", modelId);
    form.append("backend", backend);
    form.append("confidence", String(confidence));
    form.append("iou", String(iou));
    return fetch(`${API_URL}/detect/image`, { method: "POST", body: form }).then(
      (r) => handleResponse(r)
    );
  },

  detectVideo(
    file: File,
    modelId: string,
    backend: string,
    confidence: number,
    iou: number,
    sampleRate: number
  ): Promise<VideoDetectionResponse> {
    const form = new FormData();
    form.append("file", file);
    form.append("model_id", modelId);
    form.append("backend", backend);
    form.append("confidence", String(confidence));
    form.append("iou", String(iou));
    form.append("sample_rate", String(sampleRate));
    return fetch(`${API_URL}/detect/video`, { method: "POST", body: form }).then(
      (r) => handleResponse(r)
    );
  },

  benchmark(
    imageB64: string,
    models: string[],
    backends: string[],
    nRuns: number,
    confidence: number,
    iou: number
  ): Promise<BenchmarkResponse> {
    return fetch(`${API_URL}/detect/benchmark`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_b64: imageB64,
        models,
        backends,
        n_runs: nRuns,
        confidence,
        iou,
      }),
    }).then((r) => handleResponse(r));
  },
};
