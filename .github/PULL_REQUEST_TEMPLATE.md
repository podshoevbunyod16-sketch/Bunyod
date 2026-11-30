## Summary

- What does this PR change and why?

## Checklist

- [ ] `uv run ruff check .` and `uv run ruff format --check .` pass
- [ ] `uv run mypy src tests examples` passes with 0 errors
- [ ] `uv run pytest` passes and maintains >=60% coverage
- [ ] `uv run bandit -c pyproject.toml -r src -ll` passes with 0 issues
- [ ] `web/` checks (`npm run typecheck && npm run lint && npm run build`) pass (if touched)
- [ ] `STATUS.md` updated if module maturity changed
