"use client";

import * as React from "react";
import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  Cpu,
  Database,
  Flame,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  XCircle,
} from "lucide-react";
import { useForm } from "react-hook-form";
import { z } from "zod";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { apiClient, type TrainingJob } from "@/lib/api";

const trainingFormSchema = z.object({
  model_name: z.string().min(1, "Model ID is required"),
  dataset_source: z.string().min(1, "Dataset path or Hub ID is required"),
  backend: z.enum(["auto", "unsloth", "hf"]),
  epochs: z.coerce.number().min(0.1).max(100),
  learning_rate: z.coerce.number().positive().max(1),
  lora_rank: z.coerce.number().int().min(1).max(256),
  max_seq_length: z.coerce.number().int().min(64).max(131072),
  dry_run: z.boolean(),
});

type TrainingFormValues = z.infer<typeof trainingFormSchema>;

const inferenceSchema = z.object({
  model: z.string().min(1, "Model name is required"),
  prompt: z.string().min(1, "Prompt is required"),
  backend: z.enum(["ollama", "llama_cpp", "vllm"]),
  temperature: z.coerce.number().min(0).max(2),
  max_tokens: z.coerce.number().int().min(1).max(4096),
});

type InferenceFormValues = z.infer<typeof inferenceSchema>;

function statusTone(status: string): "default" | "success" | "warning" | "danger" {
  if (status === "completed") return "success";
  if (status === "running" || status === "pending") return "warning";
  if (status === "failed" || status === "cancelled") return "danger";
  return "default";
}

export function TrainingStudio() {
  const queryClient = useQueryClient();
  const [activeTab, setActiveTab] = React.useState<"train" | "datasets" | "inference">("train");
  const [datasetSourceInput, setDatasetSourceInput] = React.useState("./data/sample.jsonl");

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: apiClient.getHealth,
    refetchInterval: 15_000,
  });

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: apiClient.getModels,
  });

  const jobsQuery = useQuery({
    queryKey: ["training-jobs"],
    queryFn: apiClient.listTrainingJobs,
    refetchInterval: 5_000,
  });

  const trainingForm = useForm<TrainingFormValues>({
    resolver: zodResolver(trainingFormSchema),
    defaultValues: {
      model_name: "unsloth/tinyllama-bnb-4bit",
      dataset_source: "./data/sample.jsonl",
      backend: "auto",
      epochs: 1,
      learning_rate: 0.0002,
      lora_rank: 16,
      max_seq_length: 2048,
      dry_run: true,
    },
  });

  const inferenceForm = useForm<InferenceFormValues>({
    resolver: zodResolver(inferenceSchema),
    defaultValues: {
      model: "llama3.2:latest",
      prompt: "Салом! Ту ба забони тоҷикӣ сухан гуфта метавонӣ?",
      backend: "ollama",
      temperature: 0.7,
      max_tokens: 256,
    },
  });

  const createJobMutation = useMutation({
    mutationFn: apiClient.createTrainingJob,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["training-jobs"] });
    },
  });

  const cancelJobMutation = useMutation({
    mutationFn: apiClient.cancelTrainingJob,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["training-jobs"] });
    },
  });

  const previewDatasetMutation = useMutation({
    mutationFn: apiClient.previewDataset,
  });

  const generateMutation = useMutation({
    mutationFn: apiClient.generateInference,
  });

  const jobs: TrainingJob[] = jobsQuery.data ?? [];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-400 ring-1 ring-cyan-500/30">
              <Flame className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight">ModelForge AI Studio</h1>
              <p className="text-xs text-slate-400">
                Unsloth • Hugging Face TRL / PEFT • vLLM / Ollama • MCP
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <Badge tone={healthQuery.data?.status === "ok" ? "success" : "warning"}>
              <Activity className="mr-1.5 h-3 w-3" />
              {healthQuery.data?.status === "ok"
                ? `API Online v${healthQuery.data.version} (${healthQuery.data.environment})`
                : "API Offline (Start FastAPI server)"}
            </Badge>
            <Badge>
              <ShieldCheck className="mr-1.5 h-3 w-3 text-cyan-400" />
              Sandboxed Execution
            </Badge>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-6 py-6">
        <div className="flex flex-wrap gap-2">
          <Button
            variant={activeTab === "train" ? "default" : "secondary"}
            onClick={() => setActiveTab("train")}
          >
            <Cpu className="mr-2 h-4 w-4" />
            Fine-Tuning Studio
          </Button>
          <Button
            variant={activeTab === "datasets" ? "default" : "secondary"}
            onClick={() => setActiveTab("datasets")}
          >
            <Database className="mr-2 h-4 w-4" />
            Dataset Inspector
          </Button>
          <Button
            variant={activeTab === "inference" ? "default" : "secondary"}
            onClick={() => setActiveTab("inference")}
          >
            <Sparkles className="mr-2 h-4 w-4" />
            Inference Playground
          </Button>
        </div>

        {activeTab === "train" && (
          <div className="grid gap-6 lg:grid-cols-12">
            <Card className="lg:col-span-5">
              <CardHeader>
                <CardTitle>Launch LoRA / QLoRA Fine-Tuning</CardTitle>
                <CardDescription>
                  Validated via Zod + Pydantic. Select Unsloth (NVIDIA GPU) or HF TRL fallback.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <form
                  className="space-y-4"
                  onSubmit={trainingForm.handleSubmit((values) => createJobMutation.mutate(values))}
                >
                  <div className="space-y-1.5">
                    <Label htmlFor="model_name">Model ID</Label>
                    <Input id="model_name" {...trainingForm.register("model_name")} />
                    {trainingForm.formState.errors.model_name && (
                      <p className="text-xs text-rose-400">
                        {trainingForm.formState.errors.model_name.message}
                      </p>
                    )}
                  </div>

                  {modelsQuery.data?.presets && (
                    <div className="flex flex-wrap gap-1.5">
                      {modelsQuery.data.presets.map((preset) => (
                        <button
                          key={preset.model_id}
                          type="button"
                          onClick={() => trainingForm.setValue("model_name", preset.model_id)}
                          className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-300 hover:border-cyan-500/60 hover:text-cyan-300"
                        >
                          {preset.family}: {preset.model_id}
                        </button>
                      ))}
                    </div>
                  )}

                  <div className="space-y-1.5">
                    <Label htmlFor="dataset_source">Dataset Source (JSONL / HF Hub)</Label>
                    <Input id="dataset_source" {...trainingForm.register("dataset_source")} />
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div className="space-y-1.5">
                      <Label htmlFor="backend">Trainer Backend</Label>
                      <select
                        id="backend"
                        {...trainingForm.register("backend")}
                        className="flex h-9 w-full rounded-md border border-slate-700 bg-slate-950 px-3 text-sm text-slate-100"
                      >
                        <option value="auto">auto (Unsloth → HF)</option>
                        <option value="unsloth">unsloth (CUDA)</option>
                        <option value="hf">hf (Transformers + PEFT)</option>
                      </select>
                    </div>
                    <div className="space-y-1.5">
                      <Label htmlFor="lora_rank">LoRA Rank (r)</Label>
                      <Input id="lora_rank" type="number" {...trainingForm.register("lora_rank")} />
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-3">
                    <div className="space-y-1.5">
                      <Label htmlFor="epochs">Epochs</Label>
                      <Input
                        id="epochs"
                        type="number"
                        step="0.5"
                        {...trainingForm.register("epochs")}
                      />
                    </div>
                    <div className="space-y-1.5">
                      <Label htmlFor="learning_rate">Learning Rate</Label>
                      <Input
                        id="learning_rate"
                        type="number"
                        step="0.0001"
                        {...trainingForm.register("learning_rate")}
                      />
                    </div>
                    <div className="space-y-1.5">
                      <Label htmlFor="max_seq_length">Context Length</Label>
                      <Input
                        id="max_seq_length"
                        type="number"
                        {...trainingForm.register("max_seq_length")}
                      />
                    </div>
                  </div>

                  <label className="flex items-center gap-2 text-xs text-slate-300">
                    <input
                      type="checkbox"
                      className="h-4 w-4 rounded border-slate-700 bg-slate-950"
                      {...trainingForm.register("dry_run")}
                    />
                    Dry-run validation only (verify config without GPU weights)
                  </label>

                  {createJobMutation.error && (
                    <p className="rounded-md border border-rose-500/40 bg-rose-500/10 p-2 text-xs text-rose-300">
                      {createJobMutation.error.message}
                    </p>
                  )}

                  <Button type="submit" className="w-full" disabled={createJobMutation.isPending}>
                    <Play className="mr-2 h-4 w-4" />
                    {createJobMutation.isPending ? "Submitting..." : "Submit Training Job"}
                  </Button>
                </form>
              </CardContent>
            </Card>

            <Card className="lg:col-span-7">
              <CardHeader className="flex flex-row items-center justify-between">
                <div>
                  <CardTitle>Training Jobs Queue</CardTitle>
                  <CardDescription>
                    Persisted in SQLModel + Alembic database. Auto-refreshes every 5s.
                  </CardDescription>
                </div>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => void queryClient.invalidateQueries({ queryKey: ["training-jobs"] })}
                >
                  <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
                  Refresh
                </Button>
              </CardHeader>
              <CardContent>
                {jobs.length === 0 ? (
                  <div className="rounded-lg border border-dashed border-slate-800 p-8 text-center text-sm text-slate-400">
                    No training jobs recorded yet. Submit a dry-run or live job on the left.
                  </div>
                ) : (
                  <div className="space-y-3">
                    {jobs.map((job) => (
                      <div
                        key={job.id}
                        className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-950/70 p-3"
                      >
                        <div className="space-y-1">
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-xs text-cyan-400">{job.id}</span>
                            <Badge tone={statusTone(job.status)}>{job.status}</Badge>
                            <Badge>{job.backend}</Badge>
                          </div>
                          <p className="text-sm font-medium">{job.model_name}</p>
                          <p className="text-xs text-slate-400">
                            Dataset: {job.dataset_source} • Epochs: {job.epochs} • LoRA r=
                            {job.lora_rank}
                          </p>
                        </div>

                        {(job.status === "pending" || job.status === "running") && (
                          <Button
                            variant="destructive"
                            size="sm"
                            onClick={() => cancelJobMutation.mutate(job.id)}
                          >
                            <XCircle className="mr-1.5 h-3.5 w-3.5" />
                            Cancel
                          </Button>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        )}

        {activeTab === "datasets" && (
          <Card>
            <CardHeader>
              <CardTitle>Hugging Face Datasets Inspector</CardTitle>
              <CardDescription>
                Preview local JSONL/JSON/CSV/Parquet files or Hugging Face Hub datasets.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap gap-3">
                <Input
                  value={datasetSourceInput}
                  onChange={(e) => setDatasetSourceInput(e.target.value)}
                  placeholder="./data/sample.jsonl or dataset_id"
                  className="max-w-lg"
                />
                <Button
                  onClick={() => previewDatasetMutation.mutate(datasetSourceInput)}
                  disabled={previewDatasetMutation.isPending}
                >
                  Inspect Dataset
                </Button>
              </div>
              {previewDatasetMutation.error && (
                <p className="text-xs text-rose-400">{previewDatasetMutation.error.message}</p>
              )}
              {previewDatasetMutation.data && (
                <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950 p-4">
                  <div className="flex flex-wrap gap-2 text-xs">
                    <Badge tone="success">Rows: {previewDatasetMutation.data.num_rows}</Badge>
                    <Badge>Columns: {previewDatasetMutation.data.columns.join(", ")}</Badge>
                  </div>
                  <pre className="overflow-x-auto text-xs text-slate-300">
                    {JSON.stringify(previewDatasetMutation.data.sample_rows, null, 2)}
                  </pre>
                </div>
              )}
            </CardContent>
          </Card>
        )}

        {activeTab === "inference" && (
          <Card>
            <CardHeader>
              <CardTitle>Inference Playground</CardTitle>
              <CardDescription>
                Route prompts to Ollama (desktop), llama-cpp-python (CPU/GGUF), or vLLM (GPU).
              </CardDescription>
            </CardHeader>
            <CardContent>
              <form
                className="space-y-4"
                onSubmit={inferenceForm.handleSubmit((values) => generateMutation.mutate(values))}
              >
                <div className="grid gap-3 md:grid-cols-3">
                  <div className="space-y-1.5">
                    <Label htmlFor="inf_backend">Backend</Label>
                    <select
                      id="inf_backend"
                      {...inferenceForm.register("backend")}
                      className="flex h-9 w-full rounded-md border border-slate-700 bg-slate-950 px-3 text-sm text-slate-100"
                    >
                      <option value="ollama">Ollama</option>
                      <option value="llama_cpp">llama-cpp-python (GGUF)</option>
                      <option value="vllm">vLLM</option>
                    </select>
                  </div>
                  <div className="space-y-1.5">
                    <Label htmlFor="inf_model">Model / GGUF Path</Label>
                    <Input id="inf_model" {...inferenceForm.register("model")} />
                  </div>
                  <div className="space-y-1.5">
                    <Label htmlFor="inf_max_tokens">Max Tokens</Label>
                    <Input
                      id="inf_max_tokens"
                      type="number"
                      {...inferenceForm.register("max_tokens")}
                    />
                  </div>
                </div>

                <div className="space-y-1.5">
                  <Label htmlFor="inf_prompt">Prompt</Label>
                  <textarea
                    id="inf_prompt"
                    rows={3}
                    {...inferenceForm.register("prompt")}
                    className="w-full rounded-md border border-slate-700 bg-slate-950 p-3 text-sm text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                  />
                </div>

                <Button type="submit" disabled={generateMutation.isPending}>
                  {generateMutation.isPending ? "Generating..." : "Generate Completion"}
                </Button>

                {generateMutation.error && (
                  <p className="text-xs text-rose-400">{generateMutation.error.message}</p>
                )}
                {generateMutation.data && (
                  <div className="rounded-lg border border-slate-800 bg-slate-950 p-4 text-sm text-slate-200">
                    {generateMutation.data.text}
                  </div>
                )}
              </form>
            </CardContent>
          </Card>
        )}
      </main>
    </div>
  );
}
