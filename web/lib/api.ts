export interface HealthStatus {
  status: string;
  service: string;
  version: string;
  environment: string;
}

export interface ModelPreset {
  model_id: string;
  family: string;
  recommended_backend: string;
  notes: string;
}

export interface ModelCatalogResponse {
  presets: ModelPreset[];
  registered: Array<{
    id: string;
    name: string;
    base_model: string;
    artifact_path: string;
    backend: string;
    created_at: string;
  }>;
}

export interface TrainingJob {
  id: string;
  model_name: string;
  dataset_source: string;
  backend: string;
  status: string;
  epochs: number;
  learning_rate: number;
  lora_rank: number;
  output_dir: string;
  train_loss: number | null;
  error_message: string | null;
  created_at: string;
}

export interface CreateTrainingJobInput {
  model_name: string;
  dataset_source: string;
  backend: "auto" | "unsloth" | "hf";
  epochs: number;
  learning_rate: number;
  lora_rank: number;
  max_seq_length: number;
  dry_run: boolean;
}

export interface DatasetPreview {
  source: string;
  split: string;
  num_rows: number;
  columns: string[];
  sample_rows: Array<Record<string, unknown>>;
}

export interface InferenceResponse {
  backend: string;
  model: string;
  text: string;
  tokens_generated: number | null;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // ignore non-json errors
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthStatus>("/api/v1/health"),
  getModels: () => requestJson<ModelCatalogResponse>("/api/v1/models"),
  listTrainingJobs: () => requestJson<TrainingJob[]>("/api/v1/training/jobs"),
  createTrainingJob: (payload: CreateTrainingJobInput) =>
    requestJson<TrainingJob>("/api/v1/training/jobs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  cancelTrainingJob: (jobId: string) =>
    requestJson<TrainingJob>(`/api/v1/training/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),
  previewDataset: (source: string) =>
    requestJson<DatasetPreview>("/api/v1/datasets/preview", {
      method: "POST",
      body: JSON.stringify({ source, split: "train", sample_size: 3 }),
    }),
  generateInference: (payload: {
    model: string;
    prompt: string;
    backend: "ollama" | "llama_cpp" | "vllm";
    temperature: number;
    max_tokens: number;
  }) =>
    requestJson<InferenceResponse>("/api/v1/inference/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
