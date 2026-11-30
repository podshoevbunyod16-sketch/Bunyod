<p align="center">
  <img src="docs/images/banner.png" alt="ModelForge AI Banner" width="100%" />
</p>

<h1 align="center">ModelForge AI</h1>

<p align="center">
  <strong>Production-grade LLM fine-tuning, evaluation, multi-backend inference, and MCP tooling platform.</strong>
</p>

<p align="center">
  <a href="https://github.com/podshoevbunyod16-sketch/Bunyod/actions/workflows/ci.yml">
    <img src="https://github.com/podshoevbunyod16-sketch/Bunyod/actions/workflows/ci.yml/badge.svg" alt="CI Status" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python 3.11 | 3.12" />
  <img src="https://img.shields.io/badge/Frontend-Next.js%2014%20PWA-000000?logo=nextdotjs" alt="Next.js 14" />
</p>

---

ModelForge AI is built on **proven open-source foundations** — **Unsloth**, **Hugging Face Transformers / TRL / PEFT / Datasets**, **vLLM / llama-cpp-python / Ollama**, **FastAPI**, **SQLModel + Alembic**, **Model Context Protocol (MCP)**, and **Next.js 14** — rather than reinventing custom tensor engines, tokenizers, or optimizers.

## Features

- **LoRA / QLoRA Fine-Tuning (`modelforge.core.training`)**:
  - `UnslothTrainer`: 4-bit NF4 LoRA fine-tuning via `FastLanguageModel` + `trl.SFTTrainer` on NVIDIA CUDA GPUs.
  - `HFTrainer`: Cross-platform fallback via Hugging Face `transformers` + `peft` + `trl` (works on CPU for dry-runs/smoke tests and CUDA/MPS GPUs).
- **Multilingual Datasets (`modelforge.core.datasets`)**:
  - UTF-8-safe loading and inspection of local JSONL/JSON/CSV/Parquet files and Hugging Face Hub repositories (tested with Tajik `ғ, ӣ, қ, ӯ, ҳ, ҷ`, Russian, and English).
- **Unified Inference (`modelforge.core.inference`)**:
  - `OllamaBackend` (HTTP API via `httpx`), `LlamaCppBackend` (local GGUF via `llama-cpp-python`), and `VLLMBackend` (high-throughput GPU serving via `vllm`).
- **Evaluation (`modelforge.core.evaluation`)**:
  - Accuracy, precision, recall, F1 via `scikit-learn`, perplexity from loss, and Hugging Face `evaluate` metrics.
- **MCP Tooling (`modelforge.agents`)**:
  - Real `mcp` `ClientSession` + `stdio_client` wrapper with LangChain-compatible tool descriptor adaptation.
- **Container / Namespace Sandboxing (`modelforge.security.sandbox`)**:
  - Isolates untrusted executions inside Docker (`--network=none --cap-drop=ALL --read-only`), Firejail, or nsjail.
- **FastAPI + SQLModel + Alembic (`modelforge.api`, `modelforge.db`)**:
  - Versioned `/api/v1` REST API with health checks, persisted training job queue, dataset inspector, model presets, and inference router.
- **Next.js 14 Web Studio (`web/`)**:
  - TypeScript + Tailwind CSS + React Hook Form + Zod + TanStack Query UI proxied cleanly to FastAPI.

---

## Web Studio Screenshots & CLI Demo

<p align="center">
  <img src="docs/images/studio-training.png" alt="ModelForge AI Web Studio — Fine-Tuning Launcher and Job Queue" width="100%" />
</p>

<p align="center">
  <img src="docs/images/studio-datasets-inference.png" alt="ModelForge AI Web Studio — Dataset Inspector and Inference Playground" width="100%" />
</p>

<p align="center">
  <img src="docs/images/training-progress.gif" alt="ModelForge CLI Training Progress" width="90%" />
</p>

---

## Quick Start (5 Minutes)

### 1. Prerequisites

- **Python**: `3.11` or `3.12`
- **`uv`** (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **Node.js**: `20+` (for `web/` Studio)

### 2. Install & Configure

```bash
git clone https://github.com/podshoevbunyod16-sketch/Bunyod.git
cd Bunyod

# Install core + development dependencies
uv sync --extra dev

# Optional GPU / inference extras (on machines with NVIDIA CUDA / C++ toolchain)
# uv sync --extra gpu
# uv sync --extra llama-cpp
# uv sync --extra vllm

cp .env.example .env
```

### 3. Run Diagnostics & Tests

```bash
uv run modelforge doctor
uv run pytest
```

### 4. Launch a Dry-Run or Fine-Tuning Run via CLI

```bash
# Dry-run config verification on CPU
uv run python -m modelforge.cli train \
  --model unsloth/tinyllama-bnb-4bit \
  --dataset ./examples/data/tajik_sample.jsonl \
  --dry-run

# Start FastAPI backend on port 8000
uv run uvicorn modelforge.api.main:app --host 0.0.0.0 --port 8000
```

### 5. Launch the Next.js Web Studio

```bash
cd web
npm install
npm run dev
# Open http://localhost:3000 (automatically proxies /api/v1/* to FastAPI on port 8000)
```

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Next.js 14 Web Studio (web/)"] -->|/api/v1/* proxy| API["FastAPI REST API (modelforge.api)"]
    CLI["Typer + Rich CLI (modelforge.cli)"] --> Core
    API --> Core["Core Engines (modelforge.core)"]
    API --> DB[("SQLModel + Alembic DB")]
    Core --> Train["UnslothTrainer / HFTrainer (TRL + PEFT)"]
    Core --> Data["HF Datasets Loader"]
    Core --> Infer["vLLM / llama.cpp / Ollama"]
    Core --> Eval["scikit-learn + HF evaluate"]
    API --> Agents["MCP Client + LangChain Specs"]
    Core --> Sandbox["Docker / Firejail / nsjail Sandbox"]
```

For full technical architecture, setup details, and honest constraints, see:
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/getting-started.md`](docs/getting-started.md)
- [`docs/limitations.md`](docs/limitations.md)
- [`STATUS.md`](STATUS.md) — Current module maturity (`stable`, `beta`, `experimental`, `planned`)

---

## Project Structure

```text
Bunyod/
├── src/modelforge/
│   ├── api/            # FastAPI app, dependencies, and /api/v1 routes
│   ├── cli/            # Typer + Rich CLI (`modelforge`, `python -m modelforge.cli`)
│   ├── core/
│   │   ├── training/   # Unsloth & HF Transformers/TRL/PEFT trainers
│   │   ├── datasets/   # Hugging Face Datasets loader & previewer
│   │   ├── inference/  # vLLM, llama-cpp-python, and Ollama backends
│   │   └── evaluation/ # scikit-learn & HF evaluate wrappers
│   ├── agents/         # MCP client + LangChain tool conversion
│   ├── db/             # SQLModel entities, engine cache, Alembic migrations
│   └── security/       # Docker, Firejail, and nsjail isolation sandbox
├── web/                # Next.js 14 App Router + Tailwind + Zod + TanStack Query UI
├── examples/           # Runnable scripts & sample Tajik/multilingual JSONL data
├── docs/               # Architecture, getting started, limitations, screenshots
├── docker/             # Multi-stage Dockerfiles & compose stack
└── tests/              # Unit & integration tests + coverage config
```

---

## Contributing & License

Contributions are welcome! Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) before opening a pull request.

Licensed under the [Apache License 2.0](LICENSE).
