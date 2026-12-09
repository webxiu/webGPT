/**
 * sample.js —— 对应 nanoGPT 的 sample.py
 *
 * 用法：
 *   node sample.js --out_dir=output/shakespeare_char
 *   node sample.js --out_dir=output/shakespeare_char --start='ROMEO:' --num_samples=3 --max_new_tokens=300
 *
 * 生成是「自回归」的：每次只预测下一个字符，把它拼回输入，再预测下一个 …
 */

import { GPT, GPTConfig } from './src/model.js';
import { buildConfig, toOutputDir } from './src/args.js';
import { initPool, shutdownPool } from './src/pool.js';

import fs from 'node:fs';
import { loadCheckpoint } from './src/checkpoint.js';
import { loadMeta } from './src/tokenizer.js';
import { makeRng } from './src/rng.js';
import path from 'node:path';

const defaults = {
  init_from: 'resume',
  out_dir: 'output/shakespeare_char',
  start: '\n', // 也可以用 'FILE:prompt.txt' 从文件读
  num_samples: 10,
  max_new_tokens: 500,
  temperature: 0.8, // <1 更保守，>1 更放飞
  top_k: 200, // 只保留概率最高的 200 个候选
  seed: 1337,
  dataset: null, // 不填就从 checkpoint 的 config 里读
  device: 'cpu',
  compile: false,
  dtype: 'float32',
  workers: null, // 多线程 worker 数：null = 自动，0 = 单线程
};

const { cfg } = await buildConfig(defaults, process.argv.slice(2));
// 产物统一进 output/：--out_dir=foo 这种裸名字也自动变成 output/foo
cfg.out_dir = toOutputDir(cfg.out_dir);

const ckptPath = path.join(cfg.out_dir, 'ckpt.json');
if (!fs.existsSync(ckptPath)) {
  console.error(`找不到 ${ckptPath}，请先训练：node train.js ...`);
  process.exit(1);
}
const ckpt = loadCheckpoint(ckptPath);
console.log(`loaded ${ckptPath} (iter_num=${ckpt.iterNum}, best_val_loss=${ckpt.bestValLoss.toFixed(4)})`);

const rng = makeRng(cfg.seed); // 对应 torch.manual_seed(seed)
const model = new GPT(new GPTConfig(ckpt.modelArgs), rng);
model.loadStateDict(ckpt.stateDict);
model.setTraining(false); // eval 模式：关掉 dropout

/* ---------------- 分词器 ---------------- */
const dataset = cfg.dataset || ckpt.config?.dataset || 'shakespeare_char';
const metaPath = path.join('data', dataset, 'meta.json');
if (!fs.existsSync(metaPath)) {
  console.error(`找不到 ${metaPath}，请先运行 node prepare.js`);
  process.exit(1);
}
const { tokenizer } = loadMeta(metaPath);
console.log(`loaded meta from ${metaPath} (vocab_size=${tokenizer.vocabSize})`);

// 生成时也是一堆矩阵乘，多开几个线程能明显加快（尤其在长序列上）
if (cfg.workers !== 0) {
  initPool({
    rows: ckpt.modelArgs.block_size,
    vocab: tokenizer.vocabSize,
    nEmbd: ckpt.modelArgs.n_embd,
    numWorkers: cfg.workers ?? null,
  });
}

/* ---------------- 提示词 ---------------- */
let start = String(cfg.start);
if (start.startsWith('FILE:')) start = fs.readFileSync(start.slice(5), 'utf8');
if (start === '\\n') start = '\n'; // 命令行里写 --start='\n' 时 shell 不一定会转义
const startIds = tokenizer.encode(start);
if (startIds.length === 0 && start.length > 0) {
  console.log(`警告：提示词 "${start}" 中的字符不在词表里，改为空提示`);
}
console.log(`prompt: ${JSON.stringify(start)} -> ${startIds.length} tokens`);
console.log('='.repeat(72));

/* ---------------- 采样 ---------------- */
for (let k = 0; k < cfg.num_samples; k++) {
  const out = model.generate(
    startIds.length ? startIds : [0],
    cfg.max_new_tokens,
    cfg.temperature,
    cfg.top_k,
  );
  console.log(tokenizer.decode(out));
  console.log('---------------');
}

shutdownPool();
