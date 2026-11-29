# Changelog

Все заметные изменения проекта **ModelForge AI** фиксируются в этом файле.

## [1.0.0] — 2026-11-27

### Added
- Полная инициализация платформы **ModelForge AI** с нуля (удалён устаревший исследовательский прототип).
- **ModelForge Core**: конфигурация, режимы `local`/`remote`/`hybrid`/`offline`, детектор платформ и `Low Memory Mode`, SQLite WAL хранилище, раздельная память (`project`, `agent`, `dialogue`) и локальный RAG с цитированием строк.
- **Security**: изоляция рабочих пространств `resolve_within_workspace`, одноразовые подтверждения опасных операций, хранилище секретов с редактированием логов и хеш-цепочка аудита SHA-256.
- **Model Builder, Tokenizers & Architectures**: `UnicodeBPETokenizer` и `CharTokenizer` (русский, таджикский `ғ,ӣ,қ,ӯ,ҳ,ҷ`, английский), движок обратной автодифференциации и 10 архитектур нейросетей.
- **Training, Inference & Export**: реальное обучение (`scratch`, `finetune`, `transfer`), resume из чекпоинтов, потоковая генерация с отменой, экспорт в `GGUF v3` и `Safetensors`.
- **Agents, Prompt-to-Project & Research**: 10 типов агентов, мультиагентный `StateGraph`, правка проектов текстовыми промптами с diff и `rollback`, `Research Engine` и `Experiment Registry`.
- **Integrations**: провайдеры LLM без скрытого переключения, `MCPManager` (`STDIO` + `Streamable HTTP`) со встроенным локальным MCP-сервером, плагины `tajik_text_inspector` и `architecture_advisor`.
- **UI & CLI**: приложение Flutter Material 3 (`apps/flutter_app/`, 12 экранов, RU/TG/EN), встроенный Web Studio, CLI `modelforge`.
- **CI/CD**: GitHub Actions workflows `ci.yml`, `android-build.yml`, `windows-build.yml`, `linux-build.yml`, `macos-build.yml`, `release.yml`.

### Device capability diagnostics

- Added bounded CPU matmul and isolated real NumPy AdamW step probes, with approximate memory budgeting, RSS tracking, and candidate results; exposed via CLI, API, core, builder and training engine.
- Added psutil as a base dependency. Legacy fixed limits remain in force pending a safe, verified migration; Android probing fails closed until an application memory limit is available. See `docs/CAPABILITIES.md` for safety limitations and measured results.

### Hugging Face catalog and fit estimates

- Added read-only Hub search/model metadata, memory-only fit estimates using saved doctor reports, and explicitly confirmed, size-limited downloads. No repository code is executed.
- Added CLI and API endpoints and secret-manager integration. HF inference and fine-tuning are not implemented; live HF network access was not tested in this environment.

### On-device automatic model selection

- Desktop automatic creation now selects from isolated measured training steps, including the requested loop count. Added an on-demand device recommendations API/CLI; external HF results remain estimates only.
- Android shows measured device information but does not yet have a verified isolated selection probe or on-device fine-tuning. Agent model binding and HF inference/training remain unimplemented.

### Experimental offline HF fine-tuning

- Added a CPU subprocess for a limited set of locally downloaded causal LMs in single-file safetensors format, with explicit license confirmation, offline loading without remote code, run provenance and best-effort time/RSS monitoring.
- Tested locally using synthetic GPT-2 weights and data; actual Hub models, Android, frozen builds and GPU are not verified. See `docs/HF_FINETUNING.md`.

### Desktop master-prompt foundation

- Added an audit/plan and truthful provider capability status; hardened offline loopback classification, unsafe URL handling and provider error redaction.
- Added dataset source/split provenance hashes, legacy-compatible verification, and rejected missing validation or cross-split leakage during training. Built-in fallback corpus now uses distinct training/validation records.
- Added HF fine-tuning background jobs with cancellation and truthful failure states; added desktop-only Flutter scaffold mode and macOS to the Python CI matrix. These are initial phases, not completion of the master specification.
