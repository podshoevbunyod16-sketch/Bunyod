# Известные ограничения, риски и статус проверок (v1.0.0)

В соответствии с правилами инженерной честности ModelForge AI здесь перечислены все реальные границы текущей реализации:

## 1. Масштаб локального обучения
- Встроенный тензорный движок обратной автодифференциации (`modelforge.architectures.tensor_engine` поверх `NumPy`) спроектирован для **компактных и экспериментальных моделей** (от десятков тысяч до нескольких миллионов параметров на CPU и мобильных ARM64 устройствах).
- Обучение крупных моделей (сотни миллионов и миллиарды параметров) на смартфоне или без дискретного GPU **не обещано и заблокировано** лимитами `Low Memory Mode`. Для более крупных моделей предусмотрены опциональный `PyTorch` адаптер (`pip install -e ".[torch]"`) и `Remote / Hybrid Mode`.

## 2. Доставка Python на Android ARM64
- Экран быстрого старта Android использует встроенные CPython/NumPy (Chaquopy), без сети и сервера. Полное Python-ядро, остальные разделы и совместимость с его реестром в APK не встроены: для них по-прежнему нужен Termux или сервер.

## 3. Подпись сборок Android и macOS
- В репозитории не хранятся приватные ключи подписи.
- Если в GitHub Secrets не заданы `ANDROID_KEYSTORE_BASE64`, `ANDROID_KEYSTORE_PASSWORD` и `ANDROID_KEY_ALIAS`, CI собирает `ModelForge-Android-ARM64.apk` и `.aab` с тестовой отладочной подписью (фиксируется в `ModelForge-Android-ARM64.SIGNING_STATUS.txt`), которая подходит для ручной установки и проверки, но требует релизной подписи перед публикацией в Google Play.
- Сборка `ModelForge-macOS.dmg` выполняется без платной нотаризации Apple Developer ID (фиксируется в `ModelForge-macOS.SIGNING_STATUS.txt`).

## 4. Изоляция запускаемого кода
- Модуль `run_restricted_python` запускает код и тесты в изолированной директории с очищенными переменными окружения, жёстким таймаутом и системными лимитами POSIX `RLIMIT_CPU` / `RLIMIT_AS`. Это явно маркируется как `restricted_subprocess` и не заменяет аппаратную виртуализацию / microVM при запуске враждебного кода.

## 5. Разделение автоматических CI-проверок и физических устройств
- Сборки и тесты проверяются в автоматизированных окружениях Linux x64, Windows x64, macOS и Android ARM64 Gradle CI.
- Физическая установка APK на конкретный реальный смартфон с 3 ГБ RAM, интерактивное тестирование GUI на физическом экране смартфона, а также платные облачные GPU-адаптеры и коммерческие ключи внешних провайдеров (`OpenAI`, `Composio`) требуют наличия у пользователя соответствующего физического устройства или учётных записей.

## 6. Будущие возможности (заложены архитектурно, НЕ реализованы в MVP)
- Мультимодальное обучение (изображения/аудио/видео) — `NOT IMPLEMENTED IN MVP`.
- Автоматическая аренда платных облачных GPU — `NOT IMPLEMENTED IN MVP`.
- Автоматическое самопереписывание ядра без подтверждения пользователя — намеренно отключено политикой безопасности.

## 7. Повторные проходы трансформера

В Python-ядре для `decoder_transformer` и `tiny_transformer` можно задать
`loop_passes` от 1 до 8. Один и тот же набор блоков применяется повторно и при
обучении, и при генерации; градиенты проходят через все повторения. Значение
сохраняется в спецификации и чекпоинте. Старые модели используют один проход.
Это экспериментальная архитектура, не гарантия рассуждений или качества
ведущих моделей: больше проходов увеличивает время вычислений и расход памяти.
GGUF-экспорт таких моделей отключён, поскольку совместимый исполнитель для
него не реализован; используйте чекпоинт ModelForge. Данные safetensors — только
веса с метаданными, а не самостоятельно исполняемая модель.

На Android быстрый старт обучает очень маленький символьный трансформер на CPU
(не более 20 000 символов ввода, ограниченное число шагов и ориентировочно до
90 секунд). Целевой вес является верхней границей; фактическая модель может
быть значительно меньше. Поле назначения сохраняется в метаданных, но само по
себе не добавляет знания. Качество не сопоставимо с большими языковыми моделями.

Сохраняется только последняя локальная модель в приватной папке приложения; новое
успешное обучение её заменяет. Возобновление, экспорт и перенос в реестр полного
ядра не реализованы. Закрытие приложения или завершение процесса ОС может прервать
обучение; гарантии фонового выполнения нет. На ПК быстрый старт использует
входящий в дистрибутив локальный backend, а не Android-движок. Автопоиск внешних
данных не реализован: нужны тексты пользователя.

Android APK/AAB собирается для ARM; тренировку и генерацию проверяет Android
x86_64-эмулятор в CI. На физическом ARM-смартфоне функция пока не проверена.

## Capability probe

See [CAPABILITIES.md](CAPABILITIES.md). Android application memory limits are not integrated, so Android probing is disabled; a physical phone and thermal behaviour have not been verified. RSS polling is not an enforceable hard memory limit, cgroup v1 and nonstandard mounts are not covered, and measured maxima do not replace the legacy static builder/training limits. Frozen builds cannot run the subprocess probe. A single synthetic step is not full training.

## Hugging Face catalog

See [HUGGINGFACE.md](HUGGINGFACE.md). Universal HF inference and fine-tuning are not implemented; an experimental offline fine-tuning path supports a limited subset (see HF_FINETUNING.md). Fit is an optimistic FP32 memory estimate, not a test or upper bound. Real HF API and CDN compatibility were not tested in this restricted environment; the offline test fixtures are synthetic, not recordings. Sizes may be unavailable; download then fails closed. Download limits are per request, and the API needs deployment-level authentication if exposed beyond a trusted host.
Downloaded HF files are not yet verified against cryptographic LFS hashes; only declared sizes and immutable revision are checked.

## Automatic selection

See [AUTOMATIC_DEVICE_SELECTION.md](AUTOMATIC_DEVICE_SELECTION.md). Desktop probe is one synthetic training step, not a guarantee. Android app selection still uses the prior static workflow; native memory limits and in-app isolated probing have not been verified. Agent model binding, mobile fine-tuning, and universal HF inference/fine-tuning are not implemented. A physical device, Windows/macOS, and the Android UI change were not tested.

## Experimental HF training

Only a limited offline CPU/safetensors causal-LM subset is supported, not all HF models. No Android, GPU, frozen-build, sharded-weight, pickle or LoRA support. RSS polling is not a hard cap; no real Hub model has been tested. The resulting checkpoint is not integrated into the existing inference engine. See [HF_FINETUNING.md](HF_FINETUNING.md).

## Master prompt desktop work (initial phases)

See [MASTER_PROMPT_AUDIT_2026-11-29.md](MASTER_PROMPT_AUDIT_2026-11-29.md), [PROVIDER_HUB.md](PROVIDER_HUB.md), and [DATASET_PROVENANCE.md](DATASET_PROVENANCE.md). Most target features, including QLoRA, comprehensive quantization, provider-specific training APIs and premium UI, remain unimplemented. Provider domain resolution can still enable SSRF; API authentication is incomplete. Legacy datasets have no verifiable provenance. HF job failure mapping is tested with mock outcomes; a Linux CPU synthetic HF worker was also launched and cancelled immediately after subprocess start (not after a confirmed training step).

Research architecture selection now uses validation rather than the held-out test split. General evaluation retains its legacy test-first behavior, so do not use that default for model selection. TaskManager reports a cancellation request as `queued` or `running` with stage `cancelling` until the worker acknowledges it. Non-cooperative tasks can still finish; process restart/resume is not guaranteed. The Android build workflow is now manual-only; the legacy tag/manual release workflow still includes Android and must not be triggered for this desktop-only work.

CPU LoRA is experimental and currently supports GPT-2, Llama and Qwen2 architectures; it has been trained and reloaded on synthetic Linux CPU weights (including sharded Qwen2 and PDF input), not public HF models or Windows/macOS. Adapter integration with the built-in registry/inference remains unimplemented.

`mf-int8` is a ModelForge-specific safetensors storage backend for NumPy weights; inference restores FP32 and does not provide integer acceleration or compatibility with GGUF/HF quantized runtimes. Validation-only before/after comparison is available with recorded hashes and actual metrics, but failed evaluation attempts are not yet persisted as separate reports. See `QUANTIZATION.md`.

HF dataset search is discovery only; automated internet collection, license verification and training from remote sources are not implemented. PDF extraction is in-process with limits, not a sandbox or OCR.

Unsloth integration is not implemented. Its package presence is not proof of runtime or hardware support; explicit Unsloth API requests return 501 and never fall back to PEFT. Existing PEFT remains for compatibility. See `UNSLOTH_MIGRATION.md`.
