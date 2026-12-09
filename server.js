/**
 * server.js —— webGPT 的本地网页控制台
 *
 * 用法：
 *   yarn web            # 等价于 node server.js，默认 http://127.0.0.1:5178
 *   PORT=8080 yarn web  # 换端口；NO_OPEN=1 不自动打开浏览器
 *
 * 它只做三件事，训练逻辑一行都没改：
 *   1) 托管 public/ 下的静态页面
 *   2) 把 prepare.js / train.js / sample.js 当子进程跑起来（跟你在命令行敲的完全一样）
 *   3) 把子进程的 stdout / stderr 用 SSE 实时推给页面
 */

import { SUPPORTED_LABEL, extractTextFromBuffer, isGarbledText, isSupportedDocument } from './src/extract.js';
import { createHash, randomUUID } from 'node:crypto';

import { fileURLToPath } from 'node:url';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { spawn } from 'node:child_process';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(ROOT, 'public');
const DATA_DIR = path.join(ROOT, 'data');
const CONFIG_DIR = path.join(ROOT, 'config');
// 训练/采样产物统一放 output/（和 data/ 同级），别散在根目录
const OUTPUT_DIR = path.join(ROOT, 'output');

const HOST = process.env.HOST || '127.0.0.1';
const PORT = Number(process.env.PORT || 5178);

const MAX_LOG_LINES = 8000;
const MAX_UPLOAD_BYTES = 40 * 1024 * 1024;

/* -------------------------------------------------------------------------- */
/* 任务（子进程）管理                                                          */
/* -------------------------------------------------------------------------- */

/** @type {Map<string, any>} */
const jobs = new Map();

function activeJob() {
  for (const job of jobs.values()) if (job.running) return job;
  return null;
}

function emit(job, payload) {
  for (const listener of job.listeners) {
    try {
      listener(payload);
    } catch {
      /* 页面关掉了，忽略 */
    }
  }
}

/**
 * 起一个子进程任务，并把输出缓存下来供 SSE 回放
 * @param {'prepare'|'train'|'sample'} action
 * @param {string[]} args 传给 node 的参数（不含 node 本身）
 * @param {string} label 页面展示用
 */
function startJob(action, args, label) {
  const running = activeJob();
  if (running) throw new Error(`任务「${running.label}」还在运行，请先停止它`);

  const job = {
    id: randomUUID().slice(0, 8),
    action,
    label,
    cmd: `node ${args.join(' ')}`,
    lines: [],
    listeners: new Set(),
    running: true,
    exitCode: null,
    startedAt: Date.now(),
    endedAt: null,
    child: null,
  };
  jobs.set(job.id, job);

  const push = (line, stream = 'stdout') => {
    const entry = { type: 'log', stream, line, t: Date.now() - job.startedAt };
    job.lines.push(entry);
    if (job.lines.length > MAX_LOG_LINES) job.lines.splice(0, job.lines.length - MAX_LOG_LINES);
    emit(job, entry);
  };

  push(`$ ${job.cmd}`, 'meta');

  let child;
  try {
    child = spawn(process.execPath, args, {
      cwd: ROOT,
      env: { ...process.env, FORCE_COLOR: '0', NO_COLOR: '1' },
      windowsHide: true,
    });
  } catch (err) {
    job.running = false;
    job.exitCode = -1;
    push(`启动失败：${err.message}`, 'stderr');
    emit(job, { type: 'end', exitCode: -1, durationMs: 0 });
    return job;
  }
  job.child = child;

  let rest = '';
  const onChunk = (stream) => (chunk) => {
    rest += chunk.toString('utf8');
    const parts = rest.split('\n');
    rest = parts.pop() ?? '';
    for (const part of parts) push(part.replace(/\r$/, ''), stream);
  };
  child.stdout?.on('data', onChunk('stdout'));
  child.stderr?.on('data', onChunk('stderr'));

  const finish = (code, signal) => {
    if (!job.running) return;
    if (rest) {
      push(rest.replace(/\r$/, ''));
      rest = '';
    }
    job.running = false;
    job.exitCode = code;
    job.endedAt = Date.now();
    emit(job, {
      type: 'end',
      exitCode: code,
      signal: signal ?? null,
      durationMs: job.endedAt - job.startedAt,
    });
  };

  child.on('close', (code, signal) => finish(code, signal));
  child.on('error', (err) => {
    push(`进程错误：${err.message}`, 'stderr');
    finish(-1, null);
  });

  return job;
}

function stopJob(job) {
  if (!job?.running || !job.child) return false;
  const pid = job.child.pid;
  if (process.platform === 'win32' && pid) {
    // 训练是同步死循环，SIGTERM 递不进去，只能 taskkill /F
    spawn('taskkill', ['/PID', String(pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true });
  } else {
    try {
      job.child.kill('SIGKILL');
    } catch {
      /* 已经退出了 */
    }
  }
  return true;
}

function summarizeJob(job) {
  if (!job) return null;
  return {
    id: job.id,
    action: job.action,
    label: job.label,
    cmd: job.cmd,
    running: job.running,
    exitCode: job.exitCode,
    startedAt: job.startedAt,
    endedAt: job.endedAt,
  };
}

/* -------------------------------------------------------------------------- */
/* 状态：数据集 / 输出目录 / 配置文件                                           */
/* -------------------------------------------------------------------------- */

function safeName(raw, fallback = 'mydata') {
  const name = String(raw ?? '').trim() || fallback;
  if (!/^[\p{L}\p{N}._-]{1,64}$/u.test(name) || name === '.' || name === '..') {
    throw new Error('名字只能包含中英文、数字和 . _ -（长度 1~64）');
  }
  return name;
}

/**
 * 输出目录参数：允许 `output/名字` 或裸名字（自动落到 output/ 下）。
 * 每段都按 safeName 的规则校验，防路径穿越。
 */
function safeOutDir(raw, fallback = 'out') {
  const name = String(raw ?? '').trim() || fallback;
  const parts = name.replace(/\\/g, '/').split('/');
  if (parts.length > 2) {
    throw new Error('输出目录格式：output/名字 或 名字');
  }
  for (const p of parts) {
    safeName(p); // 规则不够就抛同一套错误
  }
  return parts.length === 1 ? `output/${parts[0]}` : parts.join('/');
}

function statOf(file) {
  try {
    return fs.statSync(file);
  } catch {
    return null;
  }
}

function listDatasets() {
  if (!fs.existsSync(DATA_DIR)) return [];

  // 先按 ckpt 里记录的 dataset 归个档，页面上的「训练过的文件」就是这么来的
  const ckptsByDataset = new Map();
  for (const out of listOutDirs()) {
    if (!out.dataset) continue;
    const arr = ckptsByDataset.get(out.dataset) ?? [];
    arr.push(out);
    ckptsByDataset.set(out.dataset, arr);
  }

  return fs
    .readdirSync(DATA_DIR, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => {
      const dirPath = path.join(DATA_DIR, d.name);
      const input = statOf(path.join(dirPath, 'input.txt'));
      const trainBin = statOf(path.join(dirPath, 'train.bin'));
      const valBin = statOf(path.join(dirPath, 'val.bin'));
      const metaStat = statOf(path.join(dirPath, 'meta.json'));

      // 上传时写的 dataset.json：原始文件名 / sha256 / 字符数
      let own = {};
      try {
        own = JSON.parse(fs.readFileSync(path.join(dirPath, 'dataset.json'), 'utf8'));
      } catch {
        own = {};
      }

      let vocab = null;
      if (metaStat && metaStat.size < 4 * 1024 * 1024) {
        try {
          vocab = JSON.parse(fs.readFileSync(path.join(dirPath, 'meta.json'), 'utf8')).vocab_size ?? null;
        } catch {
          vocab = null;
        }
      }

      const ckpts = (ckptsByDataset.get(d.name) ?? [])
        .sort((a, b) => (b.mtime ?? 0) - (a.mtime ?? 0))
        .map((o) => ({
          outDir: o.name,
          sizeMB: o.sizeMB,
          iterNum: o.iterNum,
          bestValLoss: o.bestValLoss,
          mtime: o.mtime,
        }));

      return {
        dir: d.name,
        name: own.name || d.name,
        builtin: !own.name,
        hash: own.sha256 ? own.sha256.slice(0, 10) : null,
        format: own.format ?? null,
        chars: own.chars ?? input?.size ?? 0,
        unique: own.unique ?? null,
        bytes: own.bytes ?? input?.size ?? 0,
        hasInput: !!input,
        hasBins: !!(trainBin && valBin),
        tokens: trainBin ? Math.floor(trainBin.size / 2) : 0,
        valTokens: valBin ? Math.floor(valBin.size / 2) : 0,
        vocab,
        ckpts,
        updatedAt: (trainBin ?? input ?? metaStat)?.mtimeMs ?? own.updatedAt ?? null,
      };
    })
    .sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0));
}

/** 只读 ckpt.json 的尾巴拿 iter_num / best_val_loss，避免把几十 MB 的权重读进内存 */
function readCheckpointTail(file) {
  try {
    const st = fs.statSync(file);
    const n = Math.min(8192, st.size);
    const fd = fs.openSync(file, 'r');
    let text;
    try {
      const readAt = (pos, len) => {
        const buf = Buffer.alloc(len);
        fs.readSync(fd, buf, 0, len, pos);
        return buf.toString('utf8');
      };
      // 头尾各读一块：本项目和 RustGPT 的 ckpt 完全互通，但 JSON 字段顺序不同——
      // 这边把 iter_num / best_val_loss 写在尾部，RustGPT 按字母序把它们排在头部
      text = readAt(0, n) + (st.size > n ? readAt(st.size - n, n) : '');
    } finally {
      fs.closeSync(fd);
    }
    const iter = /"iter_num"\s*:\s*(\d+)/.exec(text);
    const loss = /"best_val_loss"\s*:\s*(-?[\d.eE+]+)/.exec(text);
    const dataset = /"dataset"\s*:\s*"((?:[^"\\]|\\.)*)"/.exec(text);
    return {
      iterNum: iter ? Number(iter[1]) : null,
      bestValLoss: loss ? Number(loss[1]) : null,
      dataset: dataset ? dataset[1] : null,
      mtime: st.mtimeMs,
    };
  } catch {
    return {};
  }
}

function listOutDirs() {
  const items = [];
  if (!fs.existsSync(OUTPUT_DIR)) return items;
  for (const d of fs.readdirSync(OUTPUT_DIR, { withFileTypes: true })) {
    if (!d.isDirectory() || d.name.startsWith('.')) continue;
    const ckpt = path.join(OUTPUT_DIR, d.name, 'ckpt.json');
    const st = statOf(ckpt);
    if (!st) continue;
    items.push({
      // 给前端的是相对 ROOT 的路径，train/sample 传回来原样可用
      name: `output/${d.name}`,
      sizeMB: Number((st.size / 1048576).toFixed(1)),
      ...readCheckpointTail(ckpt),
    });
  }
  return items.sort((a, b) => (b.mtime ?? 0) - (a.mtime ?? 0));
}

function listConfigs() {
  if (!fs.existsSync(CONFIG_DIR)) return [];
  return fs
    .readdirSync(CONFIG_DIR)
    .filter((f) => f.endsWith('.js'))
    .sort()
    .map((f) => ({ name: f, path: `config/${f}` }));
}

function getStatus() {
  return {
    cwd: ROOT,
    node: process.version,
    supported: SUPPORTED_LABEL,
    datasets: listDatasets(),
    outDirs: listOutDirs(),
    configs: listConfigs(),
    job: summarizeJob(activeJob()),
  };
}

/* -------------------------------------------------------------------------- */
/* HTTP 工具                                                                   */
/* -------------------------------------------------------------------------- */

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

function readBody(req, limit = MAX_UPLOAD_BYTES) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > limit) {
        reject(new Error(`请求体太大（上限 ${Math.round(limit / 1048576)} MB）`));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

async function readJson(req) {
  const buf = await readBody(req, 1024 * 1024);
  if (!buf.length) return {};
  try {
    return JSON.parse(buf.toString('utf8'));
  } catch {
    throw new Error('请求体不是合法 JSON');
  }
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
  '.map': 'application/json; charset=utf-8',
};

function serveStatic(req, res, url) {
  let pathname = decodeURIComponent(url.pathname);
  if (pathname === '/') pathname = '/index.html';

  const target = path.join(PUBLIC_DIR, path.normalize(pathname).replace(/^([/\\])+/, ''));
  if (!target.startsWith(PUBLIC_DIR)) {
    return sendJson(res, 403, { error: '禁止访问' });
  }
  const st = statOf(target);
  if (!st || !st.isFile()) {
    // 页面里的相对路径不会命中这里；其他一律 404
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    return res.end(`404 Not Found: ${pathname}`);
  }

  res.writeHead(200, {
    'Content-Type': MIME[path.extname(target).toLowerCase()] ?? 'application/octet-stream',
    'Content-Length': st.size,
    'Cache-Control': 'no-cache',
  });
  fs.createReadStream(target).pipe(res);
}

/* -------------------------------------------------------------------------- */
/* 动作：prepare / train / sample / upload                                     */
/* -------------------------------------------------------------------------- */

function numberOrUndefined(value) {
  if (value === undefined || value === null || value === '') return undefined;
  const n = Number(value);
  return Number.isFinite(n) ? n : undefined;
}

/** 文件名 -> 安全的目录名前缀（保留中文，去掉路径分隔符/空白/非法字符） */
function sanitizeFileBase(fileName) {
  const base = path
    .basename(String(fileName), path.extname(String(fileName)))
    .replace(/[\\/:*?"<>|\s]+/g, '-')
    .replace(/^[-.]+|[-.]+$/g, '')
    .slice(0, 28);
  return base || 'data';
}

function pairArgs(overrides) {
  const args = [];
  for (const [key, value] of Object.entries(overrides)) {
    if (value === undefined || value === null || value === '') continue;
    args.push(`--${key}=${value}`);
  }
  return args;
}

function handlePrepare(body) {
  const dataset = safeName(body.dataset, 'shakespeare_char');
  const datasetDir = path.join(DATA_DIR, dataset);
  const inputPath = path.join(datasetDir, 'input.txt');

  // 上传生成的数据集一定有 input.txt；没目录只会是内置样例（prepare.js 自己复制 / 下载）
  if (fs.existsSync(datasetDir) && !fs.existsSync(inputPath)) {
    throw new Error(`data/${dataset} 里没有 input.txt，先重新上传文件`);
  }

  // 已经是乱码的 input.txt 不要白白建一份垃圾词表
  if (fs.existsSync(inputPath) && isGarbledText(fs.readFileSync(inputPath, 'utf8').slice(0, 40000))) {
    throw new Error(
      `data/${dataset}/input.txt 本身就是乱码（编码在转换时丢失），建出来的词表只有几百个拉丁字符，训出来还是乱码；请重新上传该文件的 .pdf / .docx 原件`,
    );
  }

  const job = startJob('prepare', ['prepare.js', dataset], `准备数据集 ${dataset}`);
  return fs.existsSync(inputPath)
    ? { job: summarizeJob(job) }
    : { job: summarizeJob(job), note: '未找到 input.txt，将使用内置样例或在线下载' };
}

function handleTrain(body) {
  const args = ['train.js'];

  const configPath = body.config && body.config !== 'none' ? String(body.config) : '';
  if (configPath) {
    if (!/^[\w./-]+\.js$/.test(configPath)) throw new Error('配置文件路径不合法');
    if (!fs.existsSync(path.join(ROOT, configPath))) throw new Error(`配置文件不存在：${configPath}`);
    args.push(configPath);
  }

  const dataset = body.dataset ? safeName(body.dataset) : '';
  if (!dataset) throw new Error('请先在列表里选择一个数据集');
  if (!fs.existsSync(path.join(DATA_DIR, dataset, 'train.bin'))) {
    throw new Error(`data/${dataset} 还没 prepare（缺 train.bin），先点 Prepare`);
  }

  // 不填输出目录就用数据集目录名本身：output/<数据集>，和 data/<数据集> 一一对应
  const outDir = safeOutDir(body.outDir, dataset);

  args.push(
    ...pairArgs({
      dataset,
      out_dir: outDir,
      max_iters: numberOrUndefined(body.maxIters),
      eval_interval: numberOrUndefined(body.evalInterval),
      eval_iters: numberOrUndefined(body.evalIters),
      log_interval: numberOrUndefined(body.logInterval),
      batch_size: numberOrUndefined(body.batchSize),
      block_size: numberOrUndefined(body.blockSize),
      gradient_accumulation_steps: numberOrUndefined(body.gradAccum),
      n_layer: numberOrUndefined(body.nLayer),
      n_head: numberOrUndefined(body.nHead),
      n_embd: numberOrUndefined(body.nEmbd),
      dropout: numberOrUndefined(body.dropout),
      learning_rate: body.learningRate === '' || body.learningRate == null ? undefined : Number(body.learningRate),
      lr_decay_iters: numberOrUndefined(body.lrDecayIters),
      warmup_iters: numberOrUndefined(body.warmupIters),
      final_sample_tokens: numberOrUndefined(body.finalSampleTokens),
      workers: numberOrUndefined(body.workers),
      seed: numberOrUndefined(body.seed),
    }),
  );

  const job = startJob('train', args, `训练 ${dataset}`);
  return { job: summarizeJob(job), dataset, outDir };
}

function handleSample(body) {
  const args = ['sample.js'];
  // 不指定种子时每次随机：同一个模型多点几次「生成」能拿到不同文本；
  // 日志里的 --seed=xxx 就是这次用的种子，想复现就把它填回去
  const seed = numberOrUndefined(body.seed) ?? Math.floor(Math.random() * 1e9);
  args.push(
    ...pairArgs({
      out_dir: body.outDir ? safeOutDir(body.outDir) : undefined,
      start: body.prompt ? String(body.prompt) : undefined,
      num_samples: numberOrUndefined(body.numSamples),
      max_new_tokens: numberOrUndefined(body.maxNewTokens),
      temperature: numberOrUndefined(body.temperature),
      top_k: numberOrUndefined(body.topK),
      seed,
      workers: numberOrUndefined(body.workers),
    }),
  );

  const job = startJob('sample', args, `采样生成（seed ${seed}）`);
  return { job: summarizeJob(job), seed };
}

async function handleUpload(req, url) {
  const name = url.searchParams.get('name') || 'input.txt';
  if (!isSupportedDocument(name)) {
    throw new Error(`不支持的文件类型：${path.extname(name) || '(无扩展名)'}；支持 ${SUPPORTED_LABEL}`);
  }

  const buf = await readBody(req);
  if (!buf.length) throw new Error('上传内容为空（超过 40MB 也会失败）');

  const result = await extractTextFromBuffer(buf, name);
  if (!result.text.trim()) {
    return {
      ok: false,
      error: '没有抽取到文本，无法用于训练',
      warnings: result.warnings,
      format: result.format,
    };
  }

  // 文件本身就是乱码（编码在转换时丢了）就直接拦住：建出来的词表只有几百个拉丁字符，训出来的必然也是乱码
  if (result.garbled) {
    return {
      ok: false,
      error: `这个 ${result.format} 文件的内容本身就是乱码（编码在转换时丢失），训出来只会是乱码。请直接上传 .pdf / .docx 原件（PDF 抽取已内置 pdfjs，中文正常），或换成 UTF-8 编码的 .txt 再试`,
      warnings: result.warnings,
      format: result.format,
      preview: result.text.slice(0, 400),
      garbled: true,
    };
  }

  // 数据集目录 = 「文件名 + 内容 sha256 前缀」：同一个文件必定落到同一个目录（覆盖），
  // 不同文件即使同名也互不影响，之前的训练结果不会消失。
  const hash = createHash('sha256').update(buf).digest('hex');
  const dirName = `${sanitizeFileBase(name)}__${hash.slice(0, 10)}`;
  const dir = path.join(DATA_DIR, dirName);
  fs.mkdirSync(dir, { recursive: true });

  const inputPath = path.join(dir, 'input.txt');
  const previous = fs.existsSync(inputPath) ? fs.readFileSync(inputPath, 'utf8') : null;
  const textChanged = previous !== result.text;

  fs.writeFileSync(inputPath, result.text);
  // 原文件留档，方便以后回溯
  fs.writeFileSync(path.join(dir, `source${path.extname(name).toLowerCase() || '.txt'}`), buf);

  const metaPath = path.join(dir, 'dataset.json');
  let previousMeta = {};
  try {
    previousMeta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
  } catch {
    previousMeta = {};
  }
  const now = Date.now();
  fs.writeFileSync(
    metaPath,
    JSON.stringify(
      {
        name,
        format: result.format,
        sha256: hash,
        bytes: buf.length,
        chars: result.chars,
        unique: result.unique,
        createdAt: previousMeta.createdAt ?? now,
        updatedAt: now,
        warnings: result.warnings,
      },
      null,
      2,
    ),
  );

  // 正文变了就把旧的 train.bin / val.bin / meta.json 删掉（它们是派生文件），
  // 不然 prepare 会拿旧词表直接训练
  if (textChanged) {
    for (const derived of ['train.bin', 'val.bin', 'meta.json']) {
      const p = path.join(dir, derived);
      if (fs.existsSync(p)) fs.unlinkSync(p);
    }
  }

  return {
    ok: true,
    dataset: dirName,
    fileName: name,
    format: result.format,
    hash: hash.slice(0, 10),
    chars: result.chars,
    unique: result.unique,
    textChanged,
    warnings: result.warnings,
    preview: result.text.slice(0, 1200),
  };
}

/* -------------------------------------------------------------------------- */
/* 路由                                                                        */
/* -------------------------------------------------------------------------- */

async function handleApi(req, res, url) {
  const method = req.method || 'GET';
  const { pathname } = url;

  if (pathname === '/api/status' && method === 'GET') {
    return sendJson(res, 200, getStatus());
  }

  if (pathname === '/api/text' && method === 'GET') {
    const dataset = safeName(url.searchParams.get('dataset'), 'mydata');
    const file = path.join(DATA_DIR, dataset, 'input.txt');
    if (!fs.existsSync(file)) return sendJson(res, 404, { error: `data/${dataset}/input.txt 不存在` });
    const text = fs.readFileSync(file, 'utf8');
    return sendJson(res, 200, {
      dataset,
      chars: Array.from(text).length,
      preview: text.slice(0, 1200),
    });
  }

  if (pathname === '/api/upload' && method === 'POST') {
    const data = await handleUpload(req, url);
    return sendJson(res, data.ok ? 200 : 400, data);
  }

  if (pathname === '/api/prepare' && method === 'POST') {
    const data = handlePrepare(await readJson(req));
    return sendJson(res, 200, { ok: true, ...data });
  }

  if (pathname === '/api/train' && method === 'POST') {
    const data = handleTrain(await readJson(req));
    return sendJson(res, 200, { ok: true, ...data });
  }

  if (pathname === '/api/sample' && method === 'POST') {
    const data = handleSample(await readJson(req));
    return sendJson(res, 200, { ok: true, ...data });
  }

  if (pathname === '/api/stop' && method === 'POST') {
    const job = activeJob();
    if (!job) return sendJson(res, 400, { error: '当前没有正在运行的任务' });
    stopJob(job);
    return sendJson(res, 200, { ok: true, id: job.id });
  }

  const streamMatch = /^\/api\/jobs\/([^/]+)\/stream$/.exec(pathname);
  if (streamMatch && method === 'GET') {
    return streamJob(req, res, streamMatch[1]);
  }

  return sendJson(res, 404, { error: `未知接口 ${method} ${pathname}` });
}

function streamJob(req, res, id) {
  const job = jobs.get(id);
  if (!job) return sendJson(res, 404, { error: `任务 ${id} 不存在（服务重启过？）` });

  res.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache, no-transform',
    Connection: 'keep-alive',
    'X-Accel-Buffering': 'no',
  });
  const send = (payload) => res.write(`data: ${JSON.stringify(payload)}\n\n`);

  send({ type: 'meta', ...summarizeJob(job) });
  for (const entry of job.lines) send(entry);
  if (!job.running) {
    send({
      type: 'end',
      exitCode: job.exitCode,
      durationMs: (job.endedAt ?? Date.now()) - job.startedAt,
    });
    return res.end();
  }

  const ping = setInterval(() => res.write(': ping\n\n'), 15000);

  // 任务结束时把连接也收掉，否则客户端会一直等着（EventSource 会被浏览器自动重连）
  const listener = (payload) => {
    send(payload);
    if (payload.type === 'end') {
      clearInterval(ping);
      job.listeners.delete(listener);
      res.end();
    }
  };
  job.listeners.add(listener);

  req.on('close', () => {
    clearInterval(ping);
    job.listeners.delete(listener);
  });
}

/* -------------------------------------------------------------------------- */
/* 启动                                                                        */
/* -------------------------------------------------------------------------- */

const server = http.createServer((req, res) => {
  const url = new URL(req.url || '/', `http://${req.headers.host || `${HOST}:${PORT}`}`);
  Promise.resolve()
    .then(() => (url.pathname.startsWith('/api/') ? handleApi(req, res, url) : serveStatic(req, res, url)))
    .catch((err) => {
      if (res.headersSent) return res.end();
      sendJson(res, 500, { error: err?.message || String(err) });
    });
});

server.on('error', (err) => {
  if (err.code === 'EADDRINUSE') {
    console.error(`端口 ${PORT} 被占用了，换个端口：PORT=5179 yarn web`);
    process.exit(1);
  }
  throw err;
});

server.listen(PORT, HOST, () => {
  const url = `http://${HOST}:${PORT}`;
  console.log('WebGPT web 控制台已启动');
  console.log(`地址：${url}`);
  console.log(`目录：${ROOT}`);
  openBrowser(url);
});

function openBrowser(url) {
  if (process.env.NO_OPEN) return;
  try {
    if (process.platform === 'win32') {
      spawn('cmd', ['/c', 'start', '', url], { detached: true, stdio: 'ignore', windowsHide: true }).unref();
    } else if (process.platform === 'darwin') {
      spawn('open', [url], { detached: true, stdio: 'ignore' }).unref();
    } else {
      spawn('xdg-open', [url], { detached: true, stdio: 'ignore' }).unref();
    }
  } catch {
    /* 打不开就算了，地址已经打印出来了 */
  }
}
