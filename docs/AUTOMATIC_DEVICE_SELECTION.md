# Автоматический подбор по устройству

На ПК вызов `POST /api/v1/models/automatic` теперь сам выполняет ограниченные изолированные CPU-пробы с указанным числом проходов модели и выбирает из успешно прошедших один реальный шаг tiny-transformer. Размер весов сравнивается с пожеланием пользователя. Токенизатор обучается на train-части данных и может иметь немного другой размер словаря, чем в пробе; выбранная модель и её обучение не считаются проверенными до настоящего запуска. Старый планировщик `plan_model` сохранён для совместимости, но быстрый desktop-путь теперь использует замер; при ошибке пробы или отсутствии подходящего кандидата он не создаёт модель молча. В Low Memory Mode прежние ограничения сохраняются. Небольшую собственную модель ModelForge можно обучить и позже дообучить через Training Engine, но качество не гарантировано.

Запрос `POST /api/v1/system/recommendations` с `{"purpose":"model"}` или `{"purpose":"agent"}` либо команда `modelforge recommend --purpose model` запускают свежий замер на устройстве, где выполняется ядро, и возвращают успешные кандидаты и характеристики. Это может занять до установленного в capability probe тайм-аута, потребляет ресурсы и не является жёсткой защитой от OOM: см. `CAPABILITIES.md`. Если ядро расположено удалённо, измеряется оно, а не устройство пользователя. `--purpose agent` пока показывает те же кандидатные размеры **без заявления о готовности агентов**: существующий агентный исполнитель не использует `model_ref`. Автоматическое подключение модели к агенту и модельное управление агентом — NOT IMPLEMENTED.

Чтобы дополнительно искать внешний каталог, используйте `modelforge recommend --hf-query QUERY` или поле `hf_query` в API. Это отправляет запрос к Hugging Face; ничего не скачивается. Результаты внешних моделей — оценки; доступно экспериментальное локальное дообучение ограниченного набора моделей (см. HF_FINETUNING.md), но их универсальный инференс в ModelForge пока NOT IMPLEMENTED. Ошибка сети сообщается отдельно, локальный результат сохраняется. Загрузка по-прежнему требует подтверждения и имеет ограничения, описанные в `HUGGINGFACE.md`.

Android-приложение теперь считывает модель, ABI, системную RAM, PSS и `ActivityManager.memoryClass`. Последний — класс управляемой Java-кучи, **не** надёжный предел памяти native/NumPy. Невозможно честно выбрать модель по реальной изолированной пробе в этом APK: доступный subprocess probe не работает в Chaquopy. Поэтому новая рекомендация на Android недоступна; прежнее офлайн-обучение в приложении сохранено, по-прежнему использует ограниченный статический выбор и создаёт новую модель, а не дообучает старую. Реального телефона для проверки нет. Автоматическое безопасное определение лимита native-памяти, изолированная проба в приложении и мобильное дообучение — не завершены.

Телефон/планшет и ноутбук/настольный ПК не всегда можно надёжно различить: отсутствие данных о батарее не означает отсутствие ноутбука. Не проверены физические Android, ноутбук, Windows и macOS, а также собранный APK с новой индикацией. На Linux проверены настоящие шаги и отдельный интеграционный тест scratch + finetune собственной модели.

## Реальная проба

`DEVICE_SELECTION_MEASUREMENT.json` содержит единовременный замер в среде Linux x86_64, синтетические данные и seed 42, не оценку качества. Выполнено рабочим деревом поверх `5e2580e`, команда:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python - <<'PY'
import json
from pathlib import Path
from modelforge.model_builder.device_selection import probe_for_model, select_measured_model
from modelforge.platforms.detector import detect_platform
p=Path('/tmp/modelforge-device-selection'); p.mkdir(exist_ok=True)
platform=detect_platform(target_path=p)
report=probe_for_model(p, platform, vocab_size=256, loop_passes=2, target_weight_mb=1.0)
plan=select_measured_model(report, 1.0, 256, 2, platform)
Path('docs/DEVICE_SELECTION_MEASUREMENT.json').write_text(json.dumps({'report':report,'plan':{**plan,'spec':plan['spec'].model_dump()}},indent=2)+'\n')
PY
```

Размеры весов — расчёт по числу параметров; RSS и время — результаты одиночного синтетического шага. Это не замер полного дообучения и не гарантия работы на другом устройстве.

Среда: Python 3.11.2, NumPy 2.4.6. SHA-256 исходников на момент замера:

- `modelforge/platforms/capabilities.py`: `1b9c7ee6d8ab309df51e13b080cdae799a46ee47df1acd5acc126ed8a38705f1`
- `modelforge/platforms/probe_worker.py`: `ecc7a3a5446c320fd792ba029820cb5df26bb8f871933ab130666c44e4fdb861`
- `modelforge/model_builder/device_selection.py`: `6f5ceb53b594d8d618d0940803e3f015b76c06a5b8be9eaa5a2638f87cb7a489`
- `modelforge/architectures/models.py`: `42a0c68a328aae01cf796baefbe669a547cc23f9b58c8dcf8347df29e63457e5`
- `modelforge/training/engine.py`: `572148506b541ed3f8473045a22db1403d65ae3a4c6873b1d076b13e0bf51766`
