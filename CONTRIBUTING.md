# Contributing to ModelForge AI

Thank you for helping improve ModelForge AI!

## Development Workflow

1. **Fork and clone** the repository:
   ```bash
   git clone https://github.com/podshoevbunyod16-sketch/Bunyod.git
   cd Bunyod
   uv sync --extra dev
   ```

2. **Install pre-commit hooks** (optional but recommended):
   ```bash
   uv run pre-commit install
   ```

3. **Run local quality gates before opening a PR**:
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run mypy src tests examples
   uv run pytest
   uv run bandit -c pyproject.toml -r src -ll
   ```

   For frontend changes in `web/`:
   ```bash
   cd web
   npm ci
   npm run typecheck
   npm run lint
   npm run build
   ```

## Engineering Guidelines

- Use **proven upstream libraries** (`unsloth`, `transformers`, `peft`, `trl`, `datasets`, `vllm`, `llama-cpp-python`, `mcp`) rather than writing custom tensor math, tokenizers, or optimizers.
- Never use `print()` inside `src/modelforge/` — use `get_logger(...)` from `modelforge.logging` (`structlog`).
- Keep GPU-only libraries (`unsloth`, `bitsandbytes`, `vllm`, `llama-cpp-python`) as optional extras and import them lazily so CPU tests and CI pass reliably.
- Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`, `refactor:`).
- Update `STATUS.md` honestly whenever module maturity changes.
