# Аудит ModelForge по мастер-промпту v1.2

Основание: приложенный `ModelForge_AI_Master_Prompt_Combined.pdf`, 9 страниц. База `6839eab`, ветка `arena/7c9e22fa-bunyod`. Цель задания — только desktop; существующий Android-код не удаляется и не изменяется.

## Исходная проверка

Linux x86_64, Python venv, зависимости `.[full,dev]`: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest` — **62 passed, 1 skipped, 1 warning**. Пропущено HF-обучение без опциональных torch/transformers. По ошибке полный baseline включил существующий тест подготовки Android-скелета `test_android_scaffold_patch_is_idempotent`; далее Android-тесты для этой задачи не запускаются. Реальных HF-сетевых вызовов, GPU, ноутбука, Windows и macOS в этой среде нет. Текущие GitHub workflows включают Android; при реализации desktop-спецификации их необходимо исключить из соответствующих запусков, не удаляя поддержку проекта без отдельного плана.

## Карта архитектуры

`CLI / FastAPI / Web Studio / Flutter desktop → ModelForgeCore → ModelBuilder / DatasetManager / TrainingEngine / InferenceEngine / EvaluationEngine / Registry`, все используют SQLite/artifact store и отдельные секреты/политики. `TaskManager` обслуживает часть асинхронных задач. HF catalog и экспериментальный HF trainer находятся в `integrations/huggingface`; HF-результат ещё не подключён к обычному inference/registry. Внутренний RAG находится в `storage/memory_store`; он не изменяет веса.

## Матрица состояния и рисков

| Функция | Файлы | Статус | Проблема/риск | План |
|---|---|---|---|---|
| CLI/API/UI | `cli/main.py`, `backend/api.py`, `backend/web_ui.py`, `apps/flutter_app` | Частично | Нет всех целевых workflow; API не имеет полноценной авторизации; UI не покрывает спецификацию | Сохранить интерфейсы, добавлять сервисы и проверяемые действия поэтапно |
| Provider Hub | `integrations/llm_providers.py`, `security/secrets.py` | Частично | Local, OpenAI-compatible, LiteLLM; нет проверенной матрицы аккаунта; offline обходился из-за строкового сравнения localhost; fallback vault не шифрование | Сначала исправить классификацию/редакцию, отдельные возможности отмечать unknown до проверки |
| HF catalog | `integrations/huggingface/catalog.py`, `registry/fit.py` | Частично | Только модели, нет resume/отмены/проверки LFS-хешей; сетевые вызовы здесь недоступны | Добавлять безопасные возможности отдельно с проверкой живого API при доступе |
| Данные | `datasets/manager.py` | Частично | TXT/MD/JSON/JSONL/CSV; нет источников PDF/DOCX/URL, полноценного provenance и версий; fallback validation может брать train | Сохранить фиксированные splits; provenance и безопасный импорт, затем версии и качество |
| NumPy обучение | `architectures`, `training/engine.py`, `training/checkpoints.py` | Реализовано для малых моделей | Одни ограничения памяти/времени статичны, checkpoint не выбирается по лучшему validation; не все архитектуры совместимы с внешними runtime | Прозрачные лимиты и воспроизводимость, не разрушая сохранённые checkpoints |
| HF full fine-tuning | `integrations/huggingface/training*.py` | Экспериментально | Один safetensors causal LM, CPU; опубликованная модель и другие ОС не проверены, монитор RSS не жёсткий | Интеграция с jobs, сохранение provenance и тесты при наличии весов |
| LoRA/QLoRA | отсутствует | Не реализовано | Нет PEFT/TRL, CUDA, проверенных адаптеров | PEFT LoRA сначала на синтетической модели, QLoRA только при реальном GPU и совместимых версиях |
| Квантизация | `inference/gguf.py` | Частично | GGUF экспорт/проверка структуры; нет проверенного конвертера llama.cpp и большинства заявленных форматов | Не обещать GGUF runtime; создавать проверенные backend по одному |
| Evaluation | `evaluation/metrics.py` | Частично | Нет полного сравнения исходной и изменённой внешней модели и тестов регрессии | Общий benchmark и фиксированный тестовый набор, без перенастройки |
| Registry | `registry/catalog.py`, `storage` | Частично | Объекты и версии собственных моделей; нет полноценного реестра HF/adapters/quantization provenance | Добавить типизированные артефакты и миграцию без потери старых записей |
| Jobs | `core/task_manager.py` | Частично | Есть очередь и отмена, но не все операции подключены; не гарантирован restart/resume | Общие jobs и честные статусы, затем подключение операций |
| RAG | `storage/memory_store.py` | Частично | Поиск отдельно от обучения, семантические embeddings не гарантированы | Явно различать RAG/обучение, использовать проверенные embeddings |
| Security | `security/`, `backend/api.py` | Частично | Неавторизованный API, SSRF/redirect и внешнее содержимое требуют усиления; vault лишь обфусцирован | Устранять подтверждённые риски, документировать оставшиеся |
| CI | `.github/workflows/` | Частично | Ubuntu/Windows; отдельные сборки desktop; Android workflows присутствуют | Desktop-only CI для этой задачи, macOS Python; не удалять Android-файлы |

## Приоритеты и критерии

A. Зафиксировать аудит и baseline; B. provider security и достоверные capability-статусы, desktop CI и совместимость; C. provenance и безопасный импорт данных; D. воспроизводимое обучение, затем реальный LoRA на синтетическом checkpoint; E. по одному проверенному backend квантизации; F. оценка до/после и артефакты; G. UI с реальными действиями; H. desktop E2E, документация и ограничения. QLoRA/GPU и реальные HF модели не объявлять проверенными без доступа к соответствующим ресурсам. Эта таблица — план, а не заявление, что все фазы реализованы.

## Выполненные начальные изменения и оставшиеся риски

- Provider: ужесточены классификация offline и URL, скрыто тело HTTP-ошибок, добавлены честные capability-статусы. Это не полноценная SSRF-защита и не проверка реальных аккаунтов; см. `PROVIDER_HUB.md`.
- Датасеты: новые manifests и проверка целостности, проверка непустого validation и отсутствия пересечений при обучении; старые записи остаются читаемыми без доказанного provenance. См. `DATASET_PROVENANCE.md`.
- Исследовательское сравнение теперь выбирает по сохранённой validation-части вместо test; обычный публичный `evaluate_model` сохраняет прежнее поведение для обратной совместимости и может использовать test. Tokenizer seed-корпуса и экспериментальные методики ещё требуют аудита.
- HF fine-tune job — экспериментальная обёртка CPU worker, не LoRA/QLoRA; тесты jobs с mock, реальный subprocess в этом окружении не проверен. `TaskManager.cancel` может показать cancelled со stage cancelling до фактической остановки, а при гонке с завершением операция может всё же завершиться; нельзя трактовать первый ответ как подтверждение остановки worker. Полная синхронизация статусов требует отдельного исправления и тестов.
- Desktop scaffold и Python CI matrix изменены для Linux/Windows/macOS, но не проверены на Windows/macOS здесь. Android workflow переведён на ручной запуск: push/PR и слияние в main не инициируют Android build/emulator. Поддержка и ручной workflow сохранены; прежний release workflow по-прежнему включает Android при публикации тега или ручном запуске release, поэтому его в этом задании не запускать.

Проверка после начальных изменений: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest --ignore=tests/test_offline_runtime.py` — **73 passed, 1 skipped, 1 warning in 10.57s** (до добавления отдельной регрессии research). Сетевые интеграции, torch worker, GPU и сборки других ОС этим не проверены.

После добавления регрессии research повторно выполнена та же desktop-команда: **74 passed, 1 skipped, 1 warning in 10.64s**; `git diff --check` ошибок не показал.
