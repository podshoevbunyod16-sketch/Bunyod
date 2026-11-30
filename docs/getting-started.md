# Getting Started

## System Requirements

| Workload | Minimum Hardware | Notes |
| --- | --- | --- |
| API, CLI, Tests, Dataset Preview, Ollama Proxy | 2 vCPU, 4 GB RAM | Runs anywhere (Linux, macOS, Windows WSL2) |
| CPU GGUF Inference (`llama-cpp-python`) | 4 vCPU, 8–16 GB RAM | Quantized Q4_K_M models |
| LoRA / QLoRA Fine-Tuning (`unsloth` / `hf`) | NVIDIA GPU >= 8 GB VRAM + CUDA 12.x | `unsloth` requires Linux + NVIDIA CUDA |

## Local Development Setup

1. Clone the repository and sync dependencies:
   ```bash
   git clone https://github.com/podshoevbunyod16-sketch/Bunyod.git
   cd Bunyod
   uv sync --extra dev
   cp .env.example .env
   ```

2. Run database migrations:
   ```bash
   uv run alembic upgrade head
   ```

3. Verify environment health and run tests:
   ```bash
   uv run modelforge doctor
   uv run pytest
   ```

4. Start backend and Web Studio in separate terminals:
   ```bash
   # Terminal 1
   uv run uvicorn modelforge.api.main:app --host 0.0.0.0 --port 8000 --reload

   # Terminal 2
   cd web && npm install && npm run dev
   ```
