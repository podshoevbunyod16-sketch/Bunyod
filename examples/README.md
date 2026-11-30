# Examples

Run any example directly via `uv run python`:

```bash
# 1. Dry-run Tajik LLM fine-tuning (CPU-safe)
uv run python examples/01_finetune_tajik_llm.py --dry-run

# 2. Tajik UTF-8 dataset inspection + evaluation metrics
uv run python examples/02_dataset_and_eval.py

# 3. MCP tool descriptor conversion + Ollama inference setup
uv run python examples/03_inference_and_mcp.py
```
