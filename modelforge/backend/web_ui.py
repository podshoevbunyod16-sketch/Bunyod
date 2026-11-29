"""Embedded Material-3 Web Studio served by ModelForge Backend at `/` using strictly relative URLs."""

WEB_STUDIO_HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>ModelForge AI — Лаборатория моделей, агентов и исследований</title>
<style>
  :root { color-scheme: dark; --bg:#10131c; --surface:#191d29; --surface2:#222837; --field:#131722; --primary:#b6adff; --accent:#82e0ce; --text:#eef0fa; --muted:#a7afc3; --border:#303848; --shadow:0 18px 50px rgba(0,0,0,.18); --nav:#151925; }
  [data-theme="light"] { color-scheme:light; --bg:#f4f5fa; --surface:#ffffff; --surface2:#edf0f8; --field:#fafbfe; --primary:#5144b7; --accent:#087c6e; --text:#20263a; --muted:#606c82; --border:#dfe4ef; --shadow:0 14px 40px rgba(39,48,83,.07); --nav:#fff; }
  * { box-sizing:border-box; }
  html { scroll-behavior:smooth; }
  body { margin:0; min-height:100vh; display:flex; background:var(--bg); color:var(--text); font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif; font-size:14px; line-height:1.55; }
  nav { flex:0 0 242px; width:242px; position:sticky; top:0; height:100vh; padding:28px 16px; display:flex; flex-direction:column; gap:5px; background:var(--nav); border-right:1px solid var(--border); }
  .brand { display:flex; align-items:center; gap:12px; margin:0 4px 32px; }
  .brand-mark { width:38px; height:38px; display:grid; place-items:center; border-radius:12px; color:#17132e; background:linear-gradient(140deg,#d4c7ff,#8be4d4); font-weight:900; font-size:18px; }
  .brand h1 { font-size:15px; line-height:1.2; margin:0; letter-spacing:-.03em; }
  .brand small { display:block; color:var(--muted); margin-top:3px; font-size:11px; letter-spacing:.07em; text-transform:uppercase; }
  .nav-caption { margin:0 12px 7px; color:var(--muted); text-transform:uppercase; letter-spacing:.12em; font-size:10px; font-weight:700; }
  nav button { color:var(--muted); background:transparent; border:1px solid transparent; text-align:left; padding:10px 12px; border-radius:10px; cursor:pointer; font:inherit; font-size:13px; transition:background .18s,color .18s; }
  nav button:hover { background:var(--surface2); color:var(--text); }
  nav button.active { background:var(--surface2); border-color:var(--border); color:var(--text); font-weight:700; }
  nav button.active::before { content:'•'; color:var(--accent); margin-right:8px; }
  .nav-foot { margin-top:auto; padding:16px 12px 0; color:var(--muted); border-top:1px solid var(--border); font-size:11px; }
  main { flex:1; min-width:0; width:100%; padding:34px clamp(24px,4vw,64px) 72px; max-width:1600px; margin:auto; }
  .topbar { display:flex; justify-content:space-between; align-items:center; gap:18px; flex-wrap:wrap; margin-bottom:34px; }
  .topbar strong { font-size:13px; font-weight:600; }
  .topbar-tools { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  .badge, .theme-toggle { border:1px solid var(--border); background:var(--surface); color:var(--muted); border-radius:999px; padding:7px 11px; font-size:11px; font-weight:600; }
  .theme-toggle { cursor:pointer; color:var(--text); font-family:inherit; }
  .hero { position:relative; overflow:hidden; border-radius:24px; padding:38px; margin-bottom:26px; background:linear-gradient(115deg,#262647,#37335b 58%,#254b50); border:1px solid #4e4b75; color:#f8f7ff; box-shadow:var(--shadow); }
  .hero::after { content:''; position:absolute; width:220px; height:220px; right:7%; top:-85px; border:1px solid rgba(255,255,255,.18); border-radius:50%; box-shadow:0 0 0 35px rgba(255,255,255,.035),0 0 0 70px rgba(255,255,255,.035); pointer-events:none; }
  .eyebrow { text-transform:uppercase; letter-spacing:.15em; font-size:10px; font-weight:800; color:var(--accent); }
  .hero .eyebrow { color:#a7e9d9; }
  .hero h2 { font-size:clamp(26px,3.4vw,42px); line-height:1.12; letter-spacing:-.045em; margin:12px 0; max-width:680px; }
  .hero p { color:#d8d9e8; max-width:590px; margin:0; }
  .section-heading { display:flex; align-items:baseline; justify-content:space-between; gap:14px; margin:30px 0 14px; }
  .section-heading h2 { font-size:19px; margin:0; letter-spacing:-.025em; }
  .section-heading span { color:var(--muted); font-size:12px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:16px; margin-bottom:20px; }
  #statsGrid { grid-template-columns:repeat(auto-fit,minmax(135px,1fr)); }
  .card { min-width:0; background:var(--surface); border:1px solid var(--border); border-radius:18px; padding:22px; box-shadow:var(--shadow); margin-bottom:16px; }
  .grid .card { margin-bottom:0; }
  .card h3 { margin:0 0 7px; font-size:15px; line-height:1.4; letter-spacing:-.015em; color:var(--text); }
  .card p, .help { color:var(--muted); font-size:13px; }
  .stat-label { font-size:11px; color:var(--muted); font-weight:650; }
  .stat-value { font-size:27px; font-weight:750; line-height:1.2; margin-top:9px; letter-spacing:-.04em; }
  .notice { border:1px solid var(--border); border-left:3px solid var(--accent); border-radius:12px; background:var(--surface2); padding:15px 17px; margin:16px 0; }
  .notice strong { display:block; margin-bottom:3px; }
  .notice p { margin:0; }
  .step-title { display:flex; align-items:center; gap:10px; margin:26px 0 4px; font-weight:700; }
  .step-number { width:26px; height:26px; flex:none; display:grid; place-items:center; border-radius:8px; background:var(--surface2); color:var(--primary); font-size:12px; }
  label { display:block; font-size:12px; font-weight:600; color:var(--muted); margin:13px 0 5px; }
  input, select, textarea { width:100%; background:var(--field); color:var(--text); border:1px solid var(--border); border-radius:10px; padding:10px 12px; font:inherit; }
  input[type="checkbox"] { accent-color:var(--primary); margin-right:7px; }
  textarea { min-height:90px; resize:vertical; }
  .btn { margin:12px 7px 0 0; background:var(--primary); color:#17142c; font:inherit; font-weight:750; border:1px solid transparent; padding:10px 16px; border-radius:10px; cursor:pointer; transition:transform .18s,filter .18s; }
  [data-theme="light"] .btn:not(.secondary) { color:white; }
  .btn:hover:not(:disabled) { filter:brightness(1.08); transform:translateY(-1px); }
  .btn.secondary { background:var(--surface2); color:var(--text); border-color:var(--border); }
  .btn:disabled { opacity:.5; cursor:not-allowed; }
  pre { white-space:pre-wrap; overflow-wrap:anywhere; background:var(--field); border:1px solid var(--border); border-radius:12px; padding:14px; overflow:auto; font-size:12px; line-height:1.55; max-height:340px; color:var(--muted); }
  pre:empty { display:none; }
  details { margin-top:20px; border:1px solid var(--border); border-radius:14px; padding:14px 16px; }
  summary { cursor:pointer; font-weight:700; }
  .tab { display:none; } .tab.active { display:block; }
  :focus-visible { outline:3px solid var(--accent); outline-offset:3px; }
  @media (max-width:900px) { nav { flex-basis:196px; width:196px; } main { padding:24px; } }
  @media (max-width:700px) { body { flex-direction:column; } nav { position:static; width:100%; height:auto; display:flex; flex-direction:row; overflow-x:auto; padding:12px; flex:none; } nav .brand { margin:0 14px 0 0; flex:none; } nav .brand small, .nav-caption, .nav-foot { display:none; } nav button { white-space:nowrap; } main { padding:22px 16px 50px; } .hero { padding:25px; } .hero::after { opacity:.4; } }
  @media (prefers-reduced-motion:reduce) { *, *::before, *::after { scroll-behavior:auto !important; transition:none !important; } }
</style>
</head>
<body>
<nav aria-label="ModelForge Navigation">
  <div class="brand"><span class="brand-mark" aria-hidden="true">M</span><div><h1>ModelForge AI</h1><small>Творческая лаборатория</small></div></div>
  <div class="nav-caption">Рабочее пространство</div>
  <button class="active" onclick="showTab('dashboard', this)">Dashboard</button>
  <button onclick="showTab('chat', this)">AI Chat / Prompt</button>
  <button onclick="showTab('models', this)">Model Studio</button>
  <button id="navTraining" onclick="showTab('training', this)">Training Center</button>
  <button onclick="showTab('agents', this)">Agent Studio</button>
  <button onclick="showTab('promptedit', this)">Project Explorer & Diff</button>
  <button onclick="showTab('research', this)">Research Lab</button>
  <button onclick="showTab('mcp', this)">MCP & Plugins</button>
  <button onclick="showTab('monitor', this)">System & Settings</button>
  <div class="nav-foot">Локальная рабочая среда<br/>Возможности зависят от устройства</div>
</nav>
<main>
  <div class="topbar">
    <div>
      <strong id="activeProjLabel">Проект: загрузка...</strong>
    </div>
    <div class="topbar-tools">
      <span class="badge" id="modeBadge">Mode: local</span>
      <span class="badge" id="ramBadge">RAM: --</span>
      <span class="badge" id="wsBadge">Events: connecting</span>
      <button class="theme-toggle" id="themeToggle" type="button" onclick="toggleTheme()" aria-label="Переключить тему">Светлая тема</button>
    </div>
  </div>

  <section id="tab-dashboard" class="tab active">
    <div class="hero"><div class="eyebrow">MODEL FORGE / STUDIO</div><h2>Ваши идеи.<br/>Ваши модели.</h2><p>Создавайте, обучайте и исследуйте модели в едином рабочем пространстве — с контролем над данными и каждым этапом.</p><button class="btn" type="button" onclick="openTraining()">Открыть обучение →</button></div>
    <div class="section-heading"><h2>Обзор пространства</h2><span>Данные текущего проекта и системы</span></div>
    <div class="grid" id="statsGrid"></div>
    <div class="section-heading"><h2>Начните с проекта</h2><span>Создание и события</span></div>
    <div class="grid">
      <div class="card">
        <h3>Создать проект</h3>
        <label>Название проекта</label>
        <input id="projName" value="Bilingual RU-TJ Lab"/>
        <label>Описание</label>
        <input id="projDesc" value="Компактные русско-таджикские модели и исследовательские агенты"/>
        <button class="btn" onclick="createProject()">Создать проект</button>
      </div>
      <div class="card">
        <h3>Поток событий ядра (Live WebSocket)</h3>
        <pre id="eventStreamLog">Ожидание событий...</pre>
      </div>
    </div>
  </section>

  <section id="tab-chat" class="tab">
    <div class="card">
      <h3>AI Chat / Prompt Workspace</h3>
      <label>Сообщение или инструкция</label>
      <textarea id="chatInput">Салом! Привет! Расскажи о компактной модели.</textarea>
      <button class="btn" onclick="sendChat()">Отправить</button>
      <pre id="chatOut"></pre>
    </div>
  </section>

  <section id="tab-models" class="tab">
    <div class="grid">
      <div class="card">
        <h3>Model Builder (по промпту)</h3>
        <label>Описание модели обычным языком</label>
        <textarea id="modelPrompt">Создай компактную языковую модель для русского и таджикского текста с экспериментальной архитектурой</textarea>
        <button class="btn" onclick="createModelFromPrompt()">Создать модель и токенизатор</button>
        <pre id="modelCreateOut"></pre>
      </div>
      <div class="card">
        <h3>Генерация текста из чекпоинта</h3>
        <label>Model ID</label>
        <input id="inferModelId" placeholder="mdl-..."/>
        <label>Промпт</label>
        <input id="inferPrompt" value="Салом ҷаҳон! Привет"/>
        <button class="btn" onclick="runGenerate()">Сгенерировать</button>
        <button class="btn secondary" onclick="exportModel('gguf')">Экспорт GGUF v3</button>
        <pre id="inferOut"></pre>
      </div>
    </div>
  </section>

  <section id="tab-training" class="tab">
    <div class="section-heading"><div><div class="eyebrow">TRAINING CENTER</div><h2>Обучение с пониманием каждого шага</h2></div><span>Локальная обработка · проверка перед запуском</span></div>
    <div class="card">
      <div class="eyebrow">ОСНОВНОЙ ПУТЬ HF-ДООБУЧЕНИЯ</div>
      <h3>Unsloth</h3>
      <div class="notice" role="status"><strong id="unslothTitle">Проверяем состояние интеграции…</strong><p id="unslothMessage">Установка пакета сама по себе не подтверждает готовность обучения.</p></div>
      <button class="btn secondary" type="button" onclick="refreshUnsloth()">Обновить состояние</button>
      <button class="btn" type="button" disabled title="Интеграция Unsloth ещё не реализована">Запустить Unsloth</button>
      <p class="help">Кнопка станет доступна только после реализации и реальной проверки. Безопасная миграция не удаляет существующие функции.</p>
    </div>
    <div class="card">
      <h3>Training Center — Реальное обучение и чекпоинты</h3>
      <div class="grid">
        <div>
          <label>Model ID</label>
          <input id="trainModelId" placeholder="mdl-..."/>
          <label>Режим</label>
          <select id="trainMode">
            <option value="scratch">Обучение с нуля (scratch)</option>
            <option value="finetune">Fine-tuning</option>
            <option value="transfer">Transfer learning (freeze prefix)</option>
          </select>
        </div>
        <div>
          <label>Эпохи</label>
          <input id="trainEpochs" type="number" value="4" min="1" max="50"/>
          <label>Learning rate</label>
          <input id="trainLr" type="number" step="0.0005" value="0.004"/>
        </div>
      </div>
      <button class="btn" onclick="startTraining()">Запустить реальное обучение</button>
      <pre id="trainOut"></pre>
    </div>
    <details class="card">
      <summary>Совместимость: прежний экспериментальный HF / PEFT</summary>
      <h3>Hugging Face + PDF — экспериментальное LoRA на CPU</h3>
      <p>Каталог обращается к Hugging Face только после поиска. Проверьте карточку модели и права на PDF. Совместимость и объём памяти не гарантированы; OCR и автоматический поиск данных в интернете пока недоступны.</p>
      <div class="step-title"><span class="step-number">1</span> Выберите модель</div>
      <label>Поиск модели (например, название семейства)</label>
      <input id="hfQuery" placeholder="Название модели"/>
      <button class="btn secondary" onclick="searchHf()">Искать в каталоге</button>
      <label>Результат каталога</label>
      <select id="hfSelection" onchange="showHfSelection()"><option value="">Сначала выполните поиск</option></select>
      <pre id="hfInfo">Карточка появится после выбора.</pre>
      <label>Максимум загрузки, байт</label>
      <input id="hfMaxBytes" type="number" min="1" step="1" placeholder="Введите допустимый размер"/>
      <label><input id="hfConfirmDownload" type="checkbox" style="width:auto"/> Я изучил карточку и подтверждаю загрузку выбранного репозитория</label>
      <label><input id="hfConfirmUnknown" type="checkbox" style="width:auto"/> Отдельно подтверждаю загрузку при неуказанной лицензии</label>
      <button class="btn secondary" onclick="downloadHf()">Загрузить выбранную модель</button>
      <label>Локальная папка модели (заполнится после загрузки)</label>
      <input id="hfFolder" placeholder="Имя папки в hf_downloads"/>
      <div class="step-title"><span class="step-number">2</span> Подготовьте данные</div>
      <label>Найти интернет-датасеты Hugging Face по теме (только просмотр)</label>
      <input id="hfDataQuery" placeholder="Тема данных"/>
      <button class="btn secondary" onclick="searchHfData()">Найти источники данных</button>
      <pre id="hfDataOut">Поиск показывает источники и лицензии, но пока не загружает данные и не дообучает по ним.</pre>
      <label>Выберите текстовый PDF (до 10 MiB)</label>
      <input id="hfPdf" type="file" accept="application/pdf,.pdf"/>
      <label>Лицензия PDF или unspecified</label>
      <input id="hfPdfLicense" value="unspecified"/>
      <label><input id="hfPdfRights" type="checkbox" style="width:auto"/> Подтверждаю право использовать PDF для обучения</label>
      <button class="btn secondary" onclick="importHfPdf()">Подготовить датасет</button>
      <label>ID датасета (заполнится после импорта)</label>
      <input id="hfDataset" placeholder="ds-..."/>
      <div class="step-title"><span class="step-number">3</span> Запуск и состояние</div>
      <label>Лимит времени, секунд</label>
      <input id="hfSeconds" type="number" value="300" min="1" max="86400"/>
      <label>Эпохи</label>
      <input id="hfEpochs" type="number" value="1" min="1" max="100"/>
      <label><input id="hfLicense" type="checkbox" style="width:auto"/> Я проверил лицензию модели и право на дообучение</label>
      <button class="btn" onclick="startHfJob()">Запустить прежнюю PEFT LoRA-задачу</button>
      <button class="btn secondary" onclick="refreshHfJob()">Обновить статус</button>
      <button class="btn secondary" onclick="cancelHfJob()">Запросить отмену</button>
      <pre id="hfOut">Реальная доступность моделей и обучение на вашей машине не проверены.</pre>
    </details>
  </section>

  <section id="tab-agents" class="tab">
    <div class="grid">
      <div class="card">
        <h3>Agent Studio — Создание агента</h3>
        <label>Описание задачи агента</label>
        <textarea id="agentPrompt">Исследовательский агент, который изучает проект и запускает безопасные тесты маленьких моделей</textarea>
        <button class="btn" onclick="createAgent()">Создать агента</button>
        <pre id="agentCreateOut"></pre>
      </div>
      <div class="card">
        <h3>Запуск агента</h3>
        <label>Agent ID</label>
        <input id="runAgentId" placeholder="agt-..."/>
        <label>Задача</label>
        <input id="runAgentTask" value="Проверь гибридную архитектуру и файлы проекта"/>
        <button class="btn" onclick="executeAgent()">Выполнить задачу</button>
        <pre id="agentRunOut"></pre>
      </div>
    </div>
  </section>

  <section id="tab-promptedit" class="tab">
    <div class="card">
      <h3>Prompt-to-Project — Редактирование проекта с Diff и Rollback</h3>
      <label>Текстовая инструкция изменения проекта</label>
      <input id="editPromptInput" value="Добавь таджикский язык и снизь RAM"/>
      <button class="btn" onclick="applyPromptEdit()">Применить промпт и запустить тесты</button>
      <button class="btn secondary" onclick="rollbackLastEdit()">Откатить (Rollback)</button>
      <pre id="editDiffOut"></pre>
    </div>
  </section>

  <section id="tab-research" class="tab">
    <div class="card">
      <h3>Research Lab — Сравнительный эксперимент архитектур</h3>
      <label>Исследовательский вопрос</label>
      <input id="resQuestion" value="Сравнение decoder_transformer и hybrid_attention_ssm на русско-таджикском корпусе"/>
      <div class="grid">
        <div><label>Baseline</label><input id="resBase" value="decoder_transformer"/></div>
        <div><label>Candidate</label><input id="resCand" value="hybrid_attention_ssm"/></div>
      </div>
      <button class="btn" onclick="runResearch()">Запустить исследование</button>
      <pre id="resOut"></pre>
    </div>
  </section>

  <section id="tab-mcp" class="tab">
    <div class="card">
      <h3>MCP Servers & Plugins</h3>
      <button class="btn" onclick="probeBuiltinMcp()">Проверить встроенный MCP STDIO сервер</button>
      <button class="btn secondary" onclick="runTajikPlugin()">Запустить плагин Tajik Text Inspector</button>
      <pre id="mcpOut"></pre>
    </div>
  </section>

  <section id="tab-monitor" class="tab">
    <div class="card">
      <h3>System Monitor, Modes & Diagnostics (`doctor`)</h3>
      <label>Режим работы (Mode)</label>
      <select id="modeSelect">
        <option value="local">Local Mode</option>
        <option value="remote">Remote Mode</option>
        <option value="hybrid">Hybrid Mode</option>
        <option value="offline">Offline Mode (без сети)</option>
      </select>
      <button class="btn" onclick="switchMode()">Переключить режим</button>
      <button class="btn secondary" onclick="refreshDoctor()">Обновить диагностику</button>
      <pre id="doctorOut"></pre>
    </div>
  </section>
</main>

<script>
let currentProjectId = "";
let lastEditId = "";

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const button = document.getElementById('themeToggle');
  button.textContent = theme === 'dark' ? '☀ Светлая тема' : '☾ Тёмная тема';
  try { localStorage.setItem('modelforge-theme', theme); } catch (_) {}
}
function toggleTheme() { setTheme(document.documentElement.dataset.theme === 'light' ? 'dark' : 'light'); }
function openTraining() { showTab('training', document.getElementById('navTraining')); }
try { setTheme(localStorage.getItem('modelforge-theme') === 'light' ? 'light' : 'dark'); } catch (_) { setTheme('dark'); }

function showTab(name, btn) {
  document.querySelectorAll('.tab').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: {'Content-Type': 'application/json'},
    ...opts
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || JSON.stringify(data));
  return data;
}

async function refreshUnsloth() {
  try {
    const data = await api('api/v1/hf/unsloth/status');
    document.getElementById('unslothTitle').textContent = 'Интеграция Unsloth ещё не реализована';
    const installed = data.package_installed ? 'Пакет обнаружен' + (data.package_version ? ' (' + data.package_version + ')' : '') : 'Пакет не обнаружен';
    document.getElementById('unslothMessage').textContent = installed + '. Совместимость оборудования не проверена; запуск недоступен.';
  } catch (error) {
    document.getElementById('unslothTitle').textContent = 'Не удалось получить состояние Unsloth';
    document.getElementById('unslothMessage').textContent = error.message;
  }
}

let hfModels = [];
let hfJobId = '';
function hfOutput(value) { document.getElementById('hfOut').textContent = typeof value === 'string' ? value : JSON.stringify(value, null, 2); }
async function searchHf() {
  try {
    hfOutput('Запрашиваем каталог Hugging Face...');
    const data = await api('api/v1/hf/catalog?q=' + encodeURIComponent(document.getElementById('hfQuery').value.trim()) + '&limit=10');
    hfModels = data.models;
    const select = document.getElementById('hfSelection');
    select.replaceChildren();
    const placeholder = document.createElement('option'); placeholder.value = ''; placeholder.textContent = 'Выберите модель'; select.appendChild(placeholder);
    hfModels.forEach((model, i) => { const option = document.createElement('option'); option.value = String(i); option.textContent = model.repo_id; select.appendChild(option); });
    document.getElementById('hfInfo').textContent = 'Выберите модель; результаты не гарантируют совместимость.';
    hfOutput(data.warning);
  } catch (error) { hfOutput('Ошибка поиска: ' + error.message); }
}
function selectedHf() {
  const value = document.getElementById('hfSelection').value;
  return value === '' ? null : hfModels[Number(value)];
}
function showHfSelection() {
  const model = selectedHf();
  document.getElementById('hfInfo').textContent = model ? JSON.stringify(model, null, 2) : 'Модель не выбрана.';
  document.getElementById('hfConfirmDownload').checked = false;
  document.getElementById('hfConfirmUnknown').checked = false;
  document.getElementById('hfLicense').checked = false;
  document.getElementById('hfFolder').value = '';
}
async function downloadHf() {
  try {
    const model = selectedHf();
    if (!model) throw new Error('Выберите модель из каталога.');
    if (!document.getElementById('hfConfirmDownload').checked) throw new Error('Подтвердите загрузку модели.');
    const maxBytes = Number(document.getElementById('hfMaxBytes').value);
    if (!Number.isSafeInteger(maxBytes) || maxBytes < 1) throw new Error('Укажите положительный лимит загрузки в байтах.');
    hfOutput('Загрузка запущена; ожидайте завершения.');
    const data = await api('api/v1/hf/download/' + encodeURIComponent(model.repo_id), {method:'POST', body: JSON.stringify({confirmed:true, confirm_missing_license:document.getElementById('hfConfirmUnknown').checked, max_bytes:maxBytes})});
    document.getElementById('hfFolder').value = data.download_name;
    hfOutput(data);
  } catch (error) { hfOutput('Ошибка загрузки: ' + error.message); }
}
async function searchHfData() {
  try {
    const query = document.getElementById('hfDataQuery').value.trim();
    if (!query) throw new Error('Укажите тему.');
    document.getElementById('hfDataOut').textContent = 'Запрашиваем каталог датасетов...';
    const result = await api('api/v1/hf/datasets/search?q=' + encodeURIComponent(query));
    document.getElementById('hfDataOut').textContent = JSON.stringify(result, null, 2);
  } catch (error) { document.getElementById('hfDataOut').textContent = 'Ошибка поиска: ' + error.message; }
}
async function importHfPdf() {
  try {
    if (!currentProjectId) throw new Error('Сначала создайте проект.');
    if (!document.getElementById('hfPdfRights').checked) throw new Error('Подтвердите права на PDF.');
    const file = document.getElementById('hfPdf').files[0];
    if (!file) throw new Error('Выберите PDF.');
    if (file.size > 10 * 1024 * 1024) throw new Error('PDF превышает 10 MiB.');
    const encoded = await new Promise((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(String(reader.result).split(',')[1]); reader.onerror = () => reject(new Error('Не удалось прочитать файл.')); reader.readAsDataURL(file); });
    hfOutput('Извлекаем текст PDF...');
    const result = await api('api/v1/datasets/pdf', {method:'POST', body:JSON.stringify({project_id:currentProjectId, name:file.name, content_base64:encoded, license:document.getElementById('hfPdfLicense').value || 'unspecified', rights_confirmed:true})});
    document.getElementById('hfDataset').value = result.id;
    hfOutput(result);
  } catch (error) { hfOutput('Ошибка PDF: ' + error.message); }
}
async function startHfJob() {
  try {
    if (!document.getElementById('hfLicense').checked) throw new Error('Подтвердите права на дообучение модели.');
    const result = await api('api/v1/hf/finetune/jobs', {method:'POST', body:JSON.stringify({download_name:document.getElementById('hfFolder').value.trim(), dataset_id:document.getElementById('hfDataset').value.trim(), license_confirmed:true, max_seconds:Number(document.getElementById('hfSeconds').value), epochs:Number(document.getElementById('hfEpochs').value), backend:'peft', method:'lora'})});
    hfJobId = result.id;
    hfOutput(result);
  } catch (error) { hfOutput('Ошибка запуска: ' + error.message); }
}
async function refreshHfJob() {
  try { if (!hfJobId) throw new Error('Сначала запустите задачу.'); hfOutput(await api('api/v1/tasks/' + encodeURIComponent(hfJobId))); }
  catch (error) { hfOutput('Ошибка статуса: ' + error.message); }
}
async function cancelHfJob() {
  try { if (!hfJobId) throw new Error('Сначала запустите задачу.'); hfOutput(await api('api/v1/tasks/' + encodeURIComponent(hfJobId) + '/cancel', {method:'POST'})); }
  catch (error) { hfOutput('Ошибка отмены: ' + error.message); }
}

async function refreshDashboard() {
  const doc = await api('api/v1/doctor');
  document.getElementById('modeBadge').textContent = 'Mode: ' + doc.mode + (doc.platform.low_memory_mode ? ' (Low-RAM)' : '');
  document.getElementById('ramBadge').textContent = 'RAM avail: ' + doc.resources.available_ram_mb + ' MB';
  document.getElementById('doctorOut').textContent = JSON.stringify(doc, null, 2);

  const projs = await api('api/v1/projects');
  if (projs.projects.length > 0 && !currentProjectId) {
    currentProjectId = projs.projects[0].id;
  }
  document.getElementById('activeProjLabel').textContent = currentProjectId
    ? ('Активный проект: ' + currentProjectId)
    : 'Проект ещё не создан — создайте на Dashboard';

  const c = doc.counts;
  const grid = document.getElementById('statsGrid');
  grid.replaceChildren();
  [ ['Проекты', c.projects], ['Модели', c.models], ['Агенты', c.agents],
    ['Эксперименты', c.experiments], ['Датасеты', c.datasets], ['Архитектуры', c.architectures]
  ].forEach(([label, value]) => {
    const card = document.createElement('div'); card.className = 'card';
    const title = document.createElement('div'); title.className = 'stat-label'; title.textContent = label;
    const count = document.createElement('div'); count.className = 'stat-value'; count.textContent = String(value);
    card.append(title, count); grid.appendChild(card);
  });

  const models = await api('api/v1/models');
  if (models.models.length > 0) {
    const mid = models.models[0].id;
    if (!document.getElementById('inferModelId').value) document.getElementById('inferModelId').value = mid;
    if (!document.getElementById('trainModelId').value) document.getElementById('trainModelId').value = mid;
  }
  const agents = await api('api/v1/agents');
  if (agents.agents.length > 0 && !document.getElementById('runAgentId').value) {
    document.getElementById('runAgentId').value = agents.agents[0].id;
  }
}

async function ensureProject() {
  if (currentProjectId) return currentProjectId;
  const created = await api('api/v1/projects', {
    method: 'POST',
    body: JSON.stringify({name: 'Default Lab Project', description: 'Auto-created workspace'})
  });
  currentProjectId = created.id;
  await refreshDashboard();
  return currentProjectId;
}

async function createProject() {
  const p = await api('api/v1/projects', {
    method: 'POST',
    body: JSON.stringify({
      name: document.getElementById('projName').value,
      description: document.getElementById('projDesc').value
    })
  });
  currentProjectId = p.id;
  await refreshDashboard();
}

async function sendChat() {
  const pid = await ensureProject();
  const out = await api('api/v1/chat', {
    method: 'POST',
    body: JSON.stringify({project_id: pid, message: document.getElementById('chatInput').value})
  });
  document.getElementById('chatOut').textContent = JSON.stringify(out, null, 2);
}

async function createModelFromPrompt() {
  const pid = await ensureProject();
  const out = await api('api/v1/models/from-prompt', {
    method: 'POST',
    body: JSON.stringify({project_id: pid, prompt: document.getElementById('modelPrompt').value})
  });
  document.getElementById('inferModelId').value = out.id;
  document.getElementById('trainModelId').value = out.id;
  document.getElementById('modelCreateOut').textContent = JSON.stringify(out, null, 2);
  await refreshDashboard();
}

async function startTraining() {
  const mid = document.getElementById('trainModelId').value.trim();
  document.getElementById('trainOut').textContent = 'Обучение запущено...';
  const out = await api('api/v1/training/run', {
    method: 'POST',
    body: JSON.stringify({
      model_id: mid,
      mode: document.getElementById('trainMode').value,
      epochs: parseInt(document.getElementById('trainEpochs').value, 10),
      learning_rate: parseFloat(document.getElementById('trainLr').value),
      wait: true
    })
  });
  document.getElementById('trainOut').textContent = JSON.stringify(out, null, 2);
  await refreshDashboard();
}

async function runGenerate() {
  const mid = document.getElementById('inferModelId').value.trim();
  const out = await api('api/v1/inference/generate', {
    method: 'POST',
    body: JSON.stringify({model_id: mid, prompt: document.getElementById('inferPrompt').value, max_tokens: 28})
  });
  document.getElementById('inferOut').textContent = JSON.stringify(out, null, 2);
}

async function exportModel(fmt) {
  const mid = document.getElementById('inferModelId').value.trim();
  const out = await api('api/v1/models/' + encodeURIComponent(mid) + '/export', {
    method: 'POST',
    body: JSON.stringify({format: fmt})
  });
  document.getElementById('inferOut').textContent = JSON.stringify(out, null, 2);
}

async function createAgent() {
  const pid = await ensureProject();
  const out = await api('api/v1/agents/from-prompt', {
    method: 'POST',
    body: JSON.stringify({project_id: pid, prompt: document.getElementById('agentPrompt').value})
  });
  document.getElementById('runAgentId').value = out.id;
  document.getElementById('agentCreateOut').textContent = JSON.stringify(out, null, 2);
  await refreshDashboard();
}

async function executeAgent() {
  const aid = document.getElementById('runAgentId').value.trim();
  const out = await api('api/v1/agents/' + encodeURIComponent(aid) + '/run', {
    method: 'POST',
    body: JSON.stringify({prompt: document.getElementById('runAgentTask').value})
  });
  document.getElementById('agentRunOut').textContent = JSON.stringify(out, null, 2);
}

async function applyPromptEdit() {
  const pid = await ensureProject();
  const out = await api('api/v1/projects/' + encodeURIComponent(pid) + '/prompt-edit', {
    method: 'POST',
    body: JSON.stringify({prompt: document.getElementById('editPromptInput').value})
  });
  lastEditId = out.id;
  document.getElementById('editDiffOut').textContent = (out.diff_text || '(нет текстовых изменений)') + '\\n\\n' + JSON.stringify(out.test_report, null, 2);
}

async function rollbackLastEdit() {
  if (!lastEditId) { alert('Сначала примените изменение.'); return; }
  const out = await api('api/v1/prompt-edits/' + encodeURIComponent(lastEditId) + '/rollback', {method: 'POST', body: '{}'});
  document.getElementById('editDiffOut').textContent = 'Откат выполнен:\\n' + JSON.stringify(out, null, 2);
}

async function runResearch() {
  const pid = await ensureProject();
  document.getElementById('resOut').textContent = 'Выполняется контролируемый эксперимент...';
  const out = await api('api/v1/research/study', {
    method: 'POST',
    body: JSON.stringify({
      project_id: pid,
      question: document.getElementById('resQuestion').value,
      baseline_arch: document.getElementById('resBase').value,
      candidate_arch: document.getElementById('resCand').value,
      epochs: 3
    })
  });
  document.getElementById('resOut').textContent = JSON.stringify(out, null, 2);
  await refreshDashboard();
}

async function probeBuiltinMcp() {
  const probe = await api('api/v1/mcp/mcp-builtin-local/probe', {method: 'POST', body: '{}'});
  const call = await api('api/v1/mcp/mcp-builtin-local/call', {
    method: 'POST',
    body: JSON.stringify({tool_name: 'analyze_corpus_stats', arguments: {text: 'Салом ҷаҳон! Привет мир!'}})
  });
  document.getElementById('mcpOut').textContent = JSON.stringify({probe, call}, null, 2);
}

async function runTajikPlugin() {
  const out = await api('api/v1/plugins/tajik_text_inspector/run', {
    method: 'POST',
    body: JSON.stringify({inputs: {text: 'Салом ҷаҳон! Забони тоҷикӣ ва русӣ.'}})
  });
  document.getElementById('mcpOut').textContent = JSON.stringify(out, null, 2);
}

async function switchMode() {
  const m = document.getElementById('modeSelect').value;
  const out = await api('api/v1/mode', {method: 'POST', body: JSON.stringify({mode: m})});
  document.getElementById('doctorOut').textContent = JSON.stringify(out, null, 2);
  await refreshDashboard();
}

async function refreshDoctor() {
  await refreshDashboard();
}

function connectWs() {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = proto + '//' + window.location.host + window.location.pathname.replace(/\\/$/, '') + '/ws/events';
  const ws = new WebSocket(wsUrl);
  ws.onopen = () => { document.getElementById('wsBadge').textContent = 'Events: connected'; };
  ws.onmessage = (ev) => {
    const log = document.getElementById('eventStreamLog');
    const parsed = JSON.parse(ev.data);
    log.textContent = '[' + parsed.topic + '] ' + JSON.stringify(parsed.payload) + '\\n' + log.textContent.slice(0, 3000);
  };
  ws.onclose = () => {
    document.getElementById('wsBadge').textContent = 'Events: reconnecting';
    setTimeout(connectWs, 3000);
  };
}

refreshDashboard().catch(err => console.error(err));
refreshUnsloth();
connectWs();
</script>
</body>
</html>
"""
