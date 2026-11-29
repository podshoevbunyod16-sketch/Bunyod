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

## Этап 2: начало — отмена и синтетический HF worker

Промежуточное предупреждение об отмене выше относится к состоянию этапа 1. Теперь `TaskManager` сериализует изменения активной записи: запрос оставляет исходный queued/running с этапом cancelling, а terminal cancelled публикуется после подтверждения остановки или до запуска. Некоперативная завершившаяся задача остаётся completed; failure остаётся failed. При перезапуске управления старым процессом и восстановления выполнения по-прежнему нет. Порядок событий подписчиков не является транзакционной гарантией; опираться нужно на сохранённое состояние.

Linux Python 3.11, torch 2.2.2 / transformers 4.44.2 / numpy 1.26.4: команда `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_hf_finetune.py tests/test_hf_training_jobs.py tests/test_task_cancellation.py --ignore=tests/test_offline_runtime.py` до добавления теста реального subprocess — **9 passed, 2 warnings**. После добавления теста реального старта/отмены subprocess: аналогичная команда для `tests/test_hf_training_jobs.py tests/test_task_cancellation.py` — **6 passed, 2 warnings**. Синтетический HF тест выполняет реальное CPU обучение, не сетевую модель; тест отмены останавливает worker непосредственно после создания процесса и не доказывает отмену после шага обучения. Второй этап в целом не завершён.

Повторный desktop-набор с установленными optional HF зависимостями: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest --ignore=tests/test_offline_runtime.py` — **79 passed, 3 warnings in 14.77s**; `git diff --check` чист.

### Начальная LoRA-реализация

Добавлен отдельный CPU PEFT LoRA режим для GPT-2, совместимый с существующим full fine-tune по умолчанию; API/CLI принимают method и rank. Сохраняется только адаптер, базовая модель не перезаписывается, внешняя сеть и remote code отключены. PEFT и accelerate — отдельная optional-группа. На синтетических данных тест проверил обучение, изменение адаптера, повторную загрузку и отличие logits от базы; тест фиксированного split также моделирует изменение файла между проверкой и snapshot. Это не проверка опубликованной HF модели, других архитектур, GPU, QLoRA, качества языка или встроенного inference/registry. Режим и ограничения описаны в `HF_FINETUNING.md`.

Linux CPU Python 3.11, torch 2.2.2+cu121, transformers 4.44.2, peft 0.12.0, accelerate 0.34.2, numpy 1.26.4: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest --ignore=tests/test_offline_runtime.py` — **84 passed, 4 warnings in 17.94s**. `git diff --check` без ошибок. Опциональная LoRA-группа не включена в текущую CI-матрицу, следовательно эти локальные интеграционные проверки не подтверждены CI на других ОС. Этап 2 не завершён.

### Начальное версионирование датасетов

Добавлены ветвящиеся версии с только добавлением train-записей, проверкой дубликатов, подтверждением прав, lineage и хешами; validation/test родителя сохраняются без изменения. Старые записи совместимы, но происхождение без проверяемого manifest не выдумывается. CLI и API поддерживают создание и просмотр цепочки. Это не полноценный Dataset Studio: произвольные преобразования, потоковый импорт и правовая экспертиза пока отсутствуют; см. `DATASET_PROVENANCE.md`.

Linux CPU с optional HF/LoRA зависимостями: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest --ignore=tests/test_offline_runtime.py` — **91 passed, 4 warnings in 18.50s**; `git diff --check` без замечаний. Данные тестов синтетические, Android тесты не запускались. Второй этап остаётся незавершённым.

### Экспериментальная квантизация NumPy

Добавлен `mf-int8` — собственный safetensors формат, симметричная per-tensor квантизация и проверенное восстановление в FP32 для существующего NumPy inference (не integer runtime и не GGUF/HF backend). Проверки включают реальное обучение синтетической модели, экспорт, сравнение весов и forward, CLI/API генерацию и обнаружение повреждений/несовместимого tokenizer. Есть сравнение FP32 и восстановленной модели на фиксированной validation, сохраняющее реальные метрики и хеши; test не используется. Ограничения оценки и памяти подробно описаны в `QUANTIZATION.md`. Добавлен отдельный Linux CPU job для synthetic HF/LoRA; до отправки текущих изменений его выполнение на GitHub не подтверждено.

Linux CPU с установленными optional HF/LoRA зависимостями: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest --ignore=tests/test_offline_runtime.py` — **97 passed, 4 warnings in 21.96s**; `git diff --check` чист. Этап 2 не завершён.

После добавления проверки нулевых, субнормальных, больших и скалярных тензоров та же desktop-команда выполнена повторно: **98 passed, 4 warnings in 22.16s**. Локальный запуск точного набора нового HF CI job с `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` — **15 passed, 4 warnings**; сам GitHub job пока не запускался. Синтаксис workflow проверен локальным YAML-парсером из venv; первоначальный вызов системного Python не имел установленного PyYAML и был повторён через venv.

### Запрос пользователя: HF-модели и документы

Добавлены LoRA-цели Llama/Qwen2, проверка локальных safetensors-шардов, импорт текстовых PDF, окно HF/PDF в Web Studio и поиск карточек датасетов в каталоге HF (только поиск). Путь текстового PDF через API job до синтетической Qwen2 с шардированными весами реально обучен и LoRA-адаптер дважды загружен на Linux CPU; настоящих опубликованных моделей и вызовов HF в этой сети не было. Неподдерживаемые модели, QLoRA, автоматическая обработка интернет-источников и встроенный inference адаптера остаются незавершёнными. Текст PDF внутри одного документа делится по страницам/чанкам, что не гарантирует независимости validation от train. Подробности, условия лицензий и ограничения безопасности — `HF_FINETUNING.md`.

Первые синтетические проверки Llama и Qwen2 завершились ошибкой `unexpected keyword argument token_type_ids`; worker исправлен, повторный запуск успешен. Также исправлено прежнее отсечение хвоста длинных записей: текст проходит через окна с учётом ограничений модели; этот режим изменяет тренировочные шаги и не эквивалентен обучению на полном контексте.

Linux CPU Python 3.11, torch 2.2.2, transformers 4.44.2, peft 0.12.0, accelerate 0.34.2, pypdf 7.2.0: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest --ignore=tests/test_offline_runtime.py` — **109 passed, 7 warnings in 33.04s**. `node --check` синтаксиса скрипта Web Studio успешен; полноценный пользовательский браузерный и реальный сетевой тесты не проводились. GitHub CI для локальных изменений пока не запускался.

### Запрос о дизайне и Unsloth

Пользователь выбрал Unsloth как основной целевой путь HF-дообучения и отказался от удаления функций на данном этапе. Обновлены Web Studio (навигация, dashboard, группировка обучения, светлая/тёмная тема), имеющийся PEFT явно сохранён как совместимый путь. Unsloth **не реализован**: endpoint показывает только обнаружение пакета, UI не предлагает запуск, и явный `backend=unsloth` возвращает 501 без подмены PEFT. Официальные требования wheel Unsloth 2026.11.12 несовместимы с текущими ограничениями HF-зависимостей — план изолированного окружения и источники в `UNSLOTH_MIGRATION.md`. В этой среде `torch.cuda.is_available()` вернул false, а `nvidia-smi` отсутствует; другие аппаратные пути Unsloth не проверялись.

Локальная проверка `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest --ignore=tests/test_offline_runtime.py` — **112 passed, 7 warnings in 32.62s**. Скрипт Web Studio прошёл `node --check`, в jsdom с синтетическими API-ответами прошли переключение темы, навигация, заполнение dashboard, индикация Unsloth и наличие старых элементов. Это не визуальная проверка настоящим браузером, не desktop build и не тест Unsloth. GitHub CI этих локальных изменений не запускался.
