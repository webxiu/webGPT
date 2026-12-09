/**
 * app.js —— webGPT Studio 的前端逻辑
 *
 * 只做三件事：
 *   1) 上传文件（走 /api/upload，服务端负责抽取文本）
 *   2) 触发 prepare / train / sample（走 /api/*，服务端起子进程）
 *   3) 用 SSE 把子进程输出实时画到控制台
 */

const $ = (id) => document.getElementById(id);

const state = {
  jobId: null,
  running: false,
  action: null,
  source: null,
  maxIters: 0,
  startedAt: 0,
  timer: null,
  logLines: [],
  resultText: '',
  dataset: null,
  datasets: [],
};

/* -------------------------------------------------------------------------- */
/* 小工具                                                                      */
/* -------------------------------------------------------------------------- */

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.error) throw new Error(data.error || `${res.status} ${res.statusText}`);
  return data;
}

function postJson(path, body) {
  return api(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

const fmtNum = (n) => (Number(n) || 0).toLocaleString('en-US');
const fmtDuration = (ms) => {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  return `${m}m ${String(s % 60).padStart(2, '0')}s`;
};

/* -------------------------------------------------------------------------- */
/* 控制台输出                                                                  */
/* -------------------------------------------------------------------------- */

const logEl = $('log');
const resultEl = $('result');

function classify(line) {
  if (line.startsWith('$ ')) return 'meta';
  if (/(SyntaxError|TypeError|ReferenceError|Error:|error:|进程错误|启动失败|失败|找不到|cannot|ENOENT|EADDRINUSE)/.test(line)) {
    return 'err';
  }
  // 注意：不要叫 'progress' —— 顶部进度条组件的 .progress 有 height:6px，
  // 日志行会一起被压扁，所以这里用 'pct'
  if (/^\[进度\]/.test(line) || /预计还需/.test(line)) return 'pct';
  if (/^step \d+: /i.test(line) || /^iter \d+: loss/.test(line)) return 'metric';
  if (/^(-+|=+)$/.test(line.trim())) return 'dim';
  if (/^(Initializing|Resuming|saving checkpoint|found vocab_size|parallel matmul|tokens per iteration|dataset:|config file:)/.test(line)) {
    return 'info';
  }
  if (line.startsWith('! ')) return 'warn';
  return '';
}

function addLine(line, stream) {
  const div = document.createElement('div');
  div.className = `line ${stream === 'stderr' ? 'err' : classify(line)}`.trim();
  div.textContent = line.length ? line : ' ';
  logEl.appendChild(div);

  while (logEl.childElementCount > 3000) logEl.removeChild(logEl.firstChild);

  state.logLines.push(line);
  if (state.logLines.length > 20000) state.logLines.splice(0, state.logLines.length - 20000);

  if ($('autoscroll').checked) logEl.scrollTop = logEl.scrollHeight;
}

function appendResult(text) {
  state.resultText += text;
  resultEl.textContent = state.resultText;
  if ($('autoscroll').checked) resultEl.scrollTop = resultEl.scrollHeight;
}

/* -------------------------------------------------------------------------- */
/* 指标 / 进度                                                                 */
/* -------------------------------------------------------------------------- */

function setProgress(pct) {
  const v = Math.max(0, Math.min(100, pct));
  $('progressBar').style.width = `${v}%`;
  $('progressPct').textContent = `${v.toFixed(v < 10 ? 1 : 0)}%`;
}

function consumeStats(line) {
  let m;

  if ((m = /^\[进度\]\s*([\d.]+)%/.exec(line))) {
    document.querySelector('.progress').classList.remove('indeterminate');
    setProgress(Number(m[1]));
  }

  if ((m = /^iter (\d+): loss ([\d.]+), time ([\d.]+)ms, lr (\S+), (\d+) tok\/s/.exec(line))) {
    $('statIter').textContent = fmtNum(m[1]);
    $('statLoss').textContent = Number(m[2]).toFixed(4);
    $('statTps').textContent = fmtNum(m[5]);
    if (state.maxIters > 0) setProgress((Number(m[1]) / state.maxIters) * 100);
  }

  if ((m = /^step (\d+): train loss ([\d.]+), val loss ([\d.]+)/.exec(line))) {
    $('statIter').textContent = fmtNum(m[1]);
    $('statLoss').textContent = `${Number(m[2]).toFixed(4)} / ${Number(m[3]).toFixed(4)}`;
  }

  if ((m = /^iter (\d+): loss ([\d.]+)/.exec(line)) && !/time/.test(line)) {
    $('statIter').textContent = fmtNum(m[1]);
    $('statLoss').textContent = Number(m[2]).toFixed(4);
  }

  if (/^训练结束：(\d+) iters/.test(line)) setProgress(100);
}

function startTimers(label, action) {
  state.startedAt = Date.now();
  $('stageLabel').textContent = label;
  $('statTime').textContent = '0s';
  $('statIter').textContent = '–';
  $('statTps').textContent = '–';
  clearInterval(state.timer);
  state.timer = setInterval(() => {
    $('statTime').textContent = fmtDuration(Date.now() - state.startedAt);
  }, 1000);

  const bar = document.querySelector('.progress');
  if (action === 'prepare' || action === 'sample') {
    // 这两个任务没有明确的百分比，用滚动条表示「正在进行」
    bar.classList.add('indeterminate');
    setProgress(40);
  } else {
    bar.classList.remove('indeterminate');
    setProgress(0);
  }
}

function stopTimers(ok) {
  clearInterval(state.timer);
  state.timer = null;
  document.querySelector('.progress').classList.remove('indeterminate');
  if (ok) setProgress(100);
}

function setRunState(kind, text) {
  const pill = $('runState');
  pill.className = `pill ${kind}`.trim();
  $('runStateText').textContent = text;
}

/* -------------------------------------------------------------------------- */
/* 任务：启动 + 订阅                                                            */
/* -------------------------------------------------------------------------- */

function attach(job, meta = {}) {
  state.jobId = job.id;
  state.running = true;
  state.action = job.action;
  state.maxIters = Number(meta.maxIters) || 0;
  if (job.action === 'sample') {
    state.resultText = '';
    resultEl.textContent = '';
    switchView('result');
  }

  $('stopBtn').disabled = false;
  setRunState('running', `${job.label} 运行中`);
  startTimers(job.label, job.action);

  const es = new EventSource(`/api/jobs/${job.id}/stream`);
  state.source = es;

  es.onmessage = (ev) => {
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch {
      return;
    }

    if (msg.type === 'log') {
      addLine(msg.line, msg.stream);
      consumeStats(msg.line);
      if (state.action === 'sample' && msg.stream === 'stdout' && !msg.line.startsWith('$ ')) {
        appendResult(`${msg.line}\n`);
      }
    } else if (msg.type === 'end') {
      es.close();
      state.source = null;
      state.running = false;
      $('stopBtn').disabled = true;
      const ok = msg.exitCode === 0;
      stopTimers(ok);
      if (msg.exitCode === 0) {
        setRunState('done', '完成');
        $('stageLabel').textContent = `${$('stageLabel').textContent.split('·')[0].trim()} · 完成（${fmtDuration(msg.durationMs)}）`;
        addLine(`✓ 任务结束，用时 ${fmtDuration(msg.durationMs)}`, 'stdout');
      } else if (msg.exitCode === null) {
        setRunState('fail', '已停止');
        $('stageLabel').textContent = '已停止';
        addLine('× 任务被手动停止', 'stderr');
      } else {
        setRunState('fail', `失败 exit=${msg.exitCode}`);
        $('stageLabel').textContent = '失败';
        addLine(`× 任务失败，exit code ${msg.exitCode}`, 'stderr');
      }
      refresh();
    }
  };

  es.onerror = () => {
    // 服务端正常结束会关掉连接，这里只在「还认为自己该跑」的时候提示
    if (!state.running) return;
    addLine('! 与服务器的实时连接中断（任务可能仍在后台运行）', 'stderr');
    es.close();
    state.source = null;
    state.running = false;
    $('stopBtn').disabled = true;
    stopTimers(false);
    setRunState('fail', '连接中断');
  };
}

async function run(action, payload, meta = {}) {
  if (state.running) {
    addLine('! 已有任务在运行，请先停止', 'stderr');
    return;
  }
  try {
    const data = await postJson(`/api/${action}`, payload);
    if (data.note) addLine(`! ${data.note}`, 'stderr');
    attach(data.job, meta);
  } catch (err) {
    addLine(`× ${err.message}`, 'stderr');
    setRunState('fail', err.message.slice(0, 30));
  }
}

/* -------------------------------------------------------------------------- */
/* 上传                                                                        */
/* -------------------------------------------------------------------------- */

const dropzone = $('dropzone');
const fileInput = $('fileInput');

async function upload(file) {
  dropzone.classList.add('busy');
  $('fileMeta').className = 'hint';
  $('fileMeta').textContent = `解析中：${file.name}（${(file.size / 1024).toFixed(0)} KB）…`;

  try {
    const res = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, {
      method: 'POST',
      body: file,
    });
    const data = await res.json().catch(() => ({}));

    if (!res.ok || !data.ok) {
      $('fileMeta').className = 'hint err';
      $('fileMeta').textContent = `× ${data.error || '上传失败'}`;
      (data.warnings || []).forEach((w) => addLine(`! ${w}`, 'stderr'));
      return;
    }

    $('fileMeta').className = 'hint ok';
    $('fileMeta').textContent =
      `✓ ${data.fileName}（${data.format}）→ data/${data.dataset} · ` +
      `${fmtNum(data.chars)} 字符 · ${fmtNum(data.unique)} 种字符 · hash ${data.hash}`;
    $('preview').hidden = false;
    $('preview').textContent = data.preview;
    addLine(`$ upload ${data.fileName} -> data/${data.dataset} (${fmtNum(data.chars)} chars)`, 'meta');
    (data.warnings || []).forEach((w) => addLine(`! ${w}`, 'stderr'));
    if (data.textChanged === false) {
      addLine('· 和之前的文件内容完全一致，已复用原数据集（旧的 .bin 保留）', 'meta');
    } else {
      addLine('· 数据集已更新，旧的 train.bin/val.bin 作废，请重新点 Prepare', 'meta');
    }
    await refresh();
    selectDataset(data.dataset);
  } catch (err) {
    $('fileMeta').className = 'hint err';
    $('fileMeta').textContent = `× ${err.message}`;
  } finally {
    dropzone.classList.remove('busy');
    fileInput.value = '';
  }
}

dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  if (file) upload(file);
});

['dragenter', 'dragover'].forEach((type) =>
  dropzone.addEventListener(type, (ev) => {
    ev.preventDefault();
    dropzone.classList.add('dragover');
  }),
);

['dragleave', 'drop'].forEach((type) =>
  dropzone.addEventListener(type, (ev) => {
    ev.preventDefault();
    dropzone.classList.remove('dragover');
  }),
);

dropzone.addEventListener('drop', (ev) => {
  const file = ev.dataTransfer?.files?.[0];
  if (file) upload(file);
});

// 页面级拖拽不要跳出浏览器
window.addEventListener('dragover', (ev) => ev.preventDefault());
window.addEventListener('drop', (ev) => ev.preventDefault());

/* -------------------------------------------------------------------------- */
/* 按钮                                                                        */
/* -------------------------------------------------------------------------- */

$('prepareBtn').addEventListener('click', () => {
  if (!state.dataset) return addLine('! 先上传文件，或在上面的列表里选一个数据集', 'stderr');
  run('prepare', { dataset: state.dataset }, {});
});

$('trainBtn').addEventListener('click', () => {
  if (!state.dataset) return addLine('! 先上传文件，或在上面的列表里选一个数据集', 'stderr');

  const payload = {
    config: $('config').value,
    dataset: state.dataset,
    outDir: ($('outDir').value || '').trim(),
    maxIters: $('maxIters').value,
    evalInterval: $('evalInterval').value,
    evalIters: $('evalIters').value,
    logInterval: $('logInterval').value,
    batchSize: $('batchSize').value,
    blockSize: $('blockSize').value,
    nLayer: $('nLayer').value,
    nHead: $('nHead').value,
    nEmbd: $('nEmbd').value,
    dropout: $('dropout').value,
    learningRate: $('learningRate').value,
    finalSampleTokens: $('finalSampleTokens').value,
  };
  run('train', payload, { maxIters: payload.maxIters });
});

$('sampleBtn').addEventListener('click', () => {
  const payload = {
    outDir: ($('sampleOutDir').value || '').trim(),
    prompt: $('prompt').value,
    numSamples: $('numSamples').value,
    maxNewTokens: $('maxNewTokens').value,
    temperature: $('temperature').value,
    topK: $('topK').value,
    seed: $('seed').value,
  };
  if (!payload.outDir) return addLine('! 请填写 ckpt 所在目录（训练的输出目录）', 'stderr');
  run('sample', payload, {});
});

$('stopBtn').addEventListener('click', async () => {
  try {
    await postJson('/api/stop', {});
  } catch (err) {
    addLine(`× ${err.message}`, 'stderr');
  }
});

$('clearBtn').addEventListener('click', () => {
  logEl.textContent = '';
  state.logLines = [];
});

$('downloadBtn').addEventListener('click', () => {
  const blob = new Blob([state.logLines.join('\n')], { type: 'text/plain;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `webgpt-log-${new Date().toISOString().replace(/[:.]/g, '-')}.txt`;
  a.click();
  URL.revokeObjectURL(a.href);
});

$('refreshBtn').addEventListener('click', () => refresh());

/* 视图切换 */
function switchView(name) {
  document.querySelectorAll('.tab').forEach((tab) => tab.classList.toggle('active', tab.dataset.view === name));
  $('view-log').classList.toggle('active', name === 'log');
  $('view-result').classList.toggle('active', name === 'result');
}

document.querySelectorAll('.tab').forEach((tab) => {
  tab.addEventListener('click', () => switchView(tab.dataset.view));
});

/* -------------------------------------------------------------------------- */
/* 状态刷新                                                                    */
/* -------------------------------------------------------------------------- */

function fillDatalist(id, values) {
  const list = $(id);
  list.textContent = '';
  for (const v of values) {
    const opt = document.createElement('option');
    opt.value = v;
    list.appendChild(opt);
  }
}

/* -------------------------------------------------------------------------- */
/* 数据集列表（按文件内容 hash 隔离，选一行就能重训 / 看结果）                */
/* -------------------------------------------------------------------------- */

function renderDatasets() {
  const box = $('dsList');
  box.textContent = '';

  if (!state.datasets.length) {
    const empty = document.createElement('div');
    empty.className = 'ds-empty';
    empty.textContent = '还没有数据集，先上传一个文件（.txt / .md / .doc / .docx / .pdf）';
    box.appendChild(empty);
    return;
  }

  for (const ds of state.datasets) {
    const item = document.createElement('button');
    item.type = 'button';
    item.className = `ds-item${ds.dir === state.dataset ? ' active' : ''}`;
    item.dataset.dir = ds.dir;

    const head = document.createElement('div');
    head.className = 'ds-head';

    const name = document.createElement('span');
    name.className = 'ds-name';
    name.textContent = ds.name;
    name.title = ds.name;
    head.appendChild(name);

    const badge = document.createElement('span');
    if (ds.ckpts.length) {
      badge.className = 'ds-badge ok';
      badge.textContent = `已训练 ${ds.ckpts.length}`;
    } else if (ds.hasBins) {
      badge.className = 'ds-badge';
      badge.textContent = '已建词表';
    } else {
      badge.className = 'ds-badge dim';
      badge.textContent = '待 prepare';
    }
    head.appendChild(badge);
    item.appendChild(head);

    const meta = document.createElement('div');
    meta.className = 'ds-meta';
    const parts = [];
    if (ds.format) parts.push(ds.format.toUpperCase());
    if (ds.chars) parts.push(`${fmtNum(ds.chars)} 字符`);
    if (ds.vocab) parts.push(`vocab ${fmtNum(ds.vocab)}`);
    if (ds.ckpts.length && ds.ckpts[0].bestValLoss != null) {
      parts.push(`val ${ds.ckpts[0].bestValLoss.toFixed(4)}`);
    }
    meta.textContent = parts.join(' · ') || '—';
    item.appendChild(meta);

    const dirLine = document.createElement('div');
    dirLine.className = 'ds-dir';
    dirLine.textContent = `data/${ds.dir}`;
    item.appendChild(dirLine);

    item.addEventListener('click', () => selectDataset(ds.dir));
    box.appendChild(item);
  }
}

function renderDatasetInfo() {
  const ds = state.datasets.find((d) => d.dir === state.dataset);
  if (!ds) {
    $('datasetInfo').textContent = '';
    return;
  }
  $('datasetInfo').textContent = [
    `data/${ds.dir}`,
    ds.hasInput ? `input.txt ${fmtNum(ds.chars)} 字符` : '还没有 input.txt',
    ds.hasBins ? `train.bin ${fmtNum(ds.tokens)} tokens · val ${fmtNum(ds.valTokens)}` : '还没 prepare',
    ds.vocab ? `vocab ${fmtNum(ds.vocab)}` : '',
    ds.ckpts.length
      ? `模型：${ds.ckpts.map((c) => `${c.outDir}（${c.iterNum == null ? '?' : fmtNum(c.iterNum)} iters）`).join('、')}`
      : '还没训练',
  ]
    .filter(Boolean)
    .join('  ·  ');
}

function selectDataset(dir) {
  const ds = state.datasets.find((d) => d.dir === dir);
  if (!ds) return;

  state.dataset = dir;

  // 已经训练过就继续用原来的输出目录（train.js 会从 ckpt.json 接着练），否则新建一个同名目录
  // 产物统一在 output/ 下，目录名就是数据集目录名
  const latest = ds.ckpts[0];
  $('outDir').value = latest ? latest.outDir : `output/${dir}`;
  $('sampleOutDir').value = latest ? latest.outDir : `output/${dir}`;

  for (const el of $('dsList').children) {
    if (el.dataset?.dir) el.classList.toggle('active', el.dataset.dir === dir);
  }
  renderDatasetInfo();
}

async function refresh() {
  try {
    const data = await api('/api/status');

    $('nodeInfo').textContent = `node ${data.node}`;

    // 配置文件
    const select = $('config');
    const previous = select.value;
    select.textContent = '';
    for (const cfg of data.configs) {
      const opt = document.createElement('option');
      opt.value = cfg.path;
      opt.textContent = cfg.name;
      select.appendChild(opt);
    }
    if (!select.options.length) {
      const opt = document.createElement('option');
      opt.value = 'none';
      opt.textContent = '（仅用界面参数）';
      select.appendChild(opt);
    }
    if (previous && [...select.options].some((o) => o.value === previous)) select.value = previous;
    else if ([...select.options].some((o) => o.value === 'config/train_shakespeare_char.js')) {
      select.value = 'config/train_shakespeare_char.js';
    }
    $('trainCfgNote').textContent = select.value.split('/').pop();

    // 数据集列表
    state.datasets = data.datasets || [];
    if (!state.datasets.some((d) => d.dir === state.dataset)) {
      // 优先落到「训练过」的数据集，否则第一行
      const preferred = state.datasets.find((d) => d.ckpts.length) || state.datasets[0];
      state.dataset = preferred ? preferred.dir : null;
    }
    renderDatasets();
    if (state.dataset) {
      const ds = state.datasets.find((d) => d.dir === state.dataset);
      const outDir = $('outDir');
      if (!outDir.value.trim() && ds) outDir.value = ds.ckpts[0]?.outDir ?? `output/${ds.dir}`;
    }
    renderDatasetInfo();

    fillDatalist('outDirList', data.outDirs.map((o) => o.name));

    // 采样默认目录：优先当前数据集最近的模型，其次保留用户自己填的
    const sampleDir = $('sampleOutDir');
    if (!sampleDir.dataset.touched) {
      const latest = state.datasets.find((d) => d.dir === state.dataset)?.ckpts[0];
      if (latest) sampleDir.value = latest.outDir;
      else if (!sampleDir.value && data.outDirs.length) sampleDir.value = data.outDirs[0].name;
    }

    // 服务端还有任务在跑（比如刷新了页面）-> 重新挂上
    if (data.job && data.job.running && !state.running) {
      addLine('! 检测到后台还有任务在运行，正在接回输出…', 'stderr');
      attach(data.job, { maxIters: Number($('maxIters').value) || 0 });
    }
  } catch (err) {
    addLine(`× 无法获取服务状态：${err.message}`, 'stderr');
    setRunState('fail', '未连接');
  }
}

$('sampleOutDir').addEventListener('input', (ev) => {
  ev.target.dataset.touched = '1';
});

refresh();
setInterval(() => {
  // 空闲时轻量轮询，保证数据集/ckpt 列表是新的
  if (!state.running) refresh();
}, 20000);
