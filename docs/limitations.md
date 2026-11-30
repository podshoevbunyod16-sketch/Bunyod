# Limitations & Known Constraints

ModelForge AI prioritizes transparency over hype. Review these technical boundaries before deploying:

1. **Unsloth Requires Linux + NVIDIA CUDA**:
   - `UnslothTrainer` depends on `unsloth`, `xformers`, and `bitsandbytes`, which are not installed in the default CPU environment (`uv sync`).
   - On CPU-only hosts, macOS, or Windows outside WSL2, use `backend="hf"` (`HFTrainer`) for configuration verification or small CPU runs, or run fine-tuning on an NVIDIA CUDA host with `uv sync --extra gpu`.
2. **Database Job Queue Execution**:
   - The current `/api/v1/training/jobs` endpoint stores job records synchronously in SQLite/PostgreSQL and executes `dry_run=true` validation immediately. Long-running background GPU training workers (e.g., Celery / ARQ / modal GPU runners) are not bundled yet — for full GPU training runs, invoke `modelforge train` or `examples/01_finetune_tajik_llm.py`.
3. **Sandbox Binary Availability**:
   - `modelforge.security.sandbox` requires at least one host isolation binary (`docker`, `firejail`, or `nsjail`). If none is present on `PATH`, it raises `SandboxUnavailableError` cleanly rather than falling back to unsafe host execution.
4. **Inference Backends Are External or Optional Extras**:
   - `OllamaBackend` requires a reachable Ollama server (`MODELFORGE_OLLAMA_BASE_URL`, default `http://127.0.0.1:11434`).
   - `VLLMBackend` (`--extra vllm`) requires Linux + GPU; `LlamaCppBackend` (`--extra llama-cpp`) requires a C/C++ compiler toolchain when building wheels from source.
5. **Authentication & Multi-Tenancy**:
   - The v0.1 REST API does not bundle built-in OAuth/JWT tenant authentication. Bind behind an authenticating reverse proxy (Caddy, Nginx, Cloudflare Access, or Vercel/Tailscale) if exposing beyond localhost.
