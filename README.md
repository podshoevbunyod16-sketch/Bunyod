# ModelForge AI

[![CI](https://github.com/podshoevbunyod16-sketch/Bunyod/actions/workflows/ci.yml/badge.svg)](https://github.com/podshoevbunyod16-sketch/Bunyod/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)

**ModelForge AI** — production-ready платформа для дообучения, оценки и инференса языковых моделей (LLM), оркестрации агентов (MCP / LangChain) и управления экспериментами на базе проверенных библиотек экосистемы Python и Next.js.

> **Статус пересборки:** репозиторий проходит поэтапную пересборку с нуля на базе зрелых библиотек (Unsloth, Hugging Face Transformers / TRL / Datasets / PEFT, FastAPI, SQLModel, Typer, MCP, Next.js 14). Актуальный статус каждого модуля отражён в [`STATUS.md`](STATUS.md).

---

## Архитектурные принципы

- **Никаких самописных ML-движков** — обучение и дообучение строятся на Unsloth (`[gpu]`), Hugging Face `transformers`, `trl`, `peft`, `accelerate` и `datasets`.
- **Минимум собственного кода** — только оркестрация, API, CLI и Web Studio.
- **Безопасность по умолчанию** — изоляция выполнения кода через контейнеры/песочницу (Docker / Firejail / nsjail), секреты только через переменные окружения.
- **Контроль качества на каждый push** — `ruff`, `mypy`, `pytest`, `bandit` и `pip-audit` в GitHub Actions.

---

## Быстрый старт (Skeleton)

```bash
# 1. Установка uv и синхронизация зависимостей
uv sync --extra dev

# Для GPU-обучения с Unsloth и bitsandbytes (NVIDIA CUDA):
# uv sync --extra gpu --extra dev

# 2. Запуск smoke-тестов
uv run pytest -v
```

---

## Структура проекта (целевая)

```text
Bunyod/
├── .github/workflows/   # CI/CD (ruff, mypy, pytest, bandit, pip-audit)
├── src/modelforge/      # Основной Python-пакет (API, core, db, security, cli)
├── tests/               # Smoke, unit и integration тесты
├── web/                 # Next.js 14 Web Studio (планируется)
├── examples/            # Примеры дообучения (включая таджикский язык)
├── docs/                # Документация и известные ограничения
├── STATUS.md            # Таблица зрелости модулей
├── pyproject.toml       # Зафиксированные зависимости и настройки инструментов
└── LICENSE              # Apache 2.0
```

---

## Лицензия

Проект распространяется под лицензией [Apache License 2.0](LICENSE).
