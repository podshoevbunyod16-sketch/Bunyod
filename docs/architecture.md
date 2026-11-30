# Architecture

ModelForge AI separates control-plane orchestration (FastAPI, CLI, SQLModel), ML execution adapters (`core/`), external agent protocol tooling (`agents/`), and isolation primitives (`security/`).

## Design Principles

1. **No custom ML primitives**: Training delegates directly to `unsloth`, `transformers`, `peft`, and `trl`. Datasets delegate to `datasets`. Evaluation uses `scikit-learn` and `evaluate`.
2. **Optional hardware extras**: GPU-bound packages (`unsloth`, `bitsandbytes`, `vllm`, `llama-cpp-python`) are declared as optional extras in `pyproject.toml` and imported lazily at runtime so CPU environments (including GitHub Actions CI) stay fast and deterministic.
3. **Strict config & persistence**: All runtime configuration flows through Pydantic `Settings` (`MODELFORGE_*`), logs emit via `structlog`, and database state is migrated with Alembic.
4. **OS-level sandboxing**: Untrusted execution runs inside Docker (`--network=none --cap-drop=ALL --read-only`), Firejail, or nsjail rather than Python `exec()` / subprocess restriction hacks.

## Component Flow

```mermaid
flowchart TB
    subgraph ClientLayer["Clients"]
        Web["Next.js 14 Studio (web/)"]
        CLI["Typer CLI (modelforge.cli)"]
    end

    subgraph ControlPlane["Control Plane"]
        API["FastAPI (/api/v1/*)"]
        DB[("SQLModel + Alembic")]
        AuthCfg["Pydantic Settings + Structlog"]
    end

    subgraph ExecutionPlane["Execution Adapters"]
        Train["UnslothTrainer / HFTrainer"]
        DS["HF Datasets Loader"]
        Eval["scikit-learn + HF evaluate"]
        Inf["vLLM / llama.cpp / Ollama"]
        MCP["MCP ClientSession + LangChain Specs"]
        Sbx["Docker / Firejail / nsjail Sandbox"]
    end

    Web -->|/api/v1/*| API
    CLI --> Train
    CLI --> AuthCfg
    API --> DB
    API --> Train
    API --> DS
    API --> Inf
    Train --> DS
    API --> MCP
    Train -. optional isolation .-> Sbx
```
