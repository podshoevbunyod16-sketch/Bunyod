# STATUS — Статус модулей ModelForge AI

Уровни зрелости:
- **stable** — покрыто тестами, проверено в CI, готово к использованию.
- **beta** — базовый рабочий функционал, интерфейс может уточняться.
- **experimental** — прототип или аппаратно-зависимый контур, требует дополнительной проверки.
- **planned** — запланировано в дорожной карте пересборки (Этап 7).

| Модуль | Статус | Зависимости | Платформа | Примечание |
| --- | --- | --- | --- | --- |
| `modelforge` (пакет) | `beta` | Python >= 3.11 | Linux / macOS / Windows | Базовый каркас пакета и метаданные версии |
| CI Pipeline (`.github/workflows/ci.yml`) | `stable` | `uv`, `ruff`, `mypy`, `pytest`, `bandit`, `pip-audit` | Ubuntu (`ubuntu-latest`, Python 3.11 & 3.12) | Проверки качества, типизации, тестов и безопасности |
| `modelforge.config` & `modelforge.logging` | `beta` | `pydantic-settings`, `structlog` | Cross-platform | Конфигурация через `.env` и структурированные логи |
| `modelforge.api` | `beta` | `fastapi`, `uvicorn` | Cross-platform | REST API (`/health`, `/api/v1/training`, `/models`, `/datasets`, `/inference`) |
| `modelforge.cli` | `beta` | `typer`, `rich` | Cross-platform | CLI `modelforge` (`doctor`, `serve`, `train`, `version`) |
| `modelforge.core.training.unsloth_trainer` | `experimental` | `unsloth` (`[gpu]`), `trl`, `peft`, `bitsandbytes` | Linux / Windows (NVIDIA CUDA GPU) | Обёртка над Unsloth + ленивый импорт и проверка CUDA |
| `modelforge.core.training.hf_trainer` | `beta` | `transformers`, `trl`, `peft`, `accelerate` | CPU / GPU | Стандартный Hugging Face + PEFT + TRL SFTTrainer контур |
| `modelforge.core.datasets` | `beta` | `datasets` | Cross-platform | Загрузка и предпросмотр датасетов (JSONL/JSON/CSV/Parquet/HF Hub) |
| `modelforge.core.inference` | `beta` | `vllm` (`[vllm]`), `llama-cpp-python` (`[llama-cpp]`), Ollama | GPU / CPU / Edge | Адаптеры для vLLM, llama-cpp-python и Ollama |
| `modelforge.core.evaluation` | `beta` | `evaluate`, `scikit-learn` | Cross-platform | Метрики оценки (`evaluate`, `scikit-learn`, perplexity) |
| `modelforge.agents` | `beta` | `langchain`, `mcp` | Cross-platform | Клиент официального MCP SDK и схемы для LangChain |
| `modelforge.db` | `beta` | `sqlmodel`, `alembic` | Cross-platform | Модели БД (`Project`, `TrainingJob`, `ModelRecord`, `DatasetRecord`) и миграции Alembic |
| `modelforge.security.sandbox` | `beta` | Docker / Firejail / nsjail | Linux (Docker — cross-platform) | Изоляция выполнения кода без небезопасных fallback |
| `web/` (Web Studio) | `beta` | Next.js 14, TypeScript, Tailwind CSS, TanStack Query, Zod | Browser (PWA) | Студия запуска обучения, просмотра датасетов и инференса |
| `docker/` (Compose Stack) | `beta` | Docker, Docker Compose | Linux / macOS / Windows | Контейнеры `api` (non-root) + `web` + опционально `ollama` |
| `examples/` (Tutorials) | `stable` | `modelforge` | Cross-platform | Воспроизводимые примеры дообучения, оценки и MCP (проверены в CI) |
