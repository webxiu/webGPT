/**
 * train.js —— 对应 nanoGPT 的 train.py（单机版，无 DDP / wandb / fp16）
 *
 * 用法与 Python 版一致（第一个非 -- 参数是配置文件，其余 --key=value 覆盖）：
 *   node train.js config/train_shakespeare_char.js --device=cpu --compile=False \
 *     --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 \
 *     --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 \
 *     --lr_decay_iters=2000 --dropout=0.0
 *
 * 训练的本质只有 4 步，循环往复：
 *   1) 取一个 batch 的 (x, y)        —— y 就是 x 右移一位（预测下一个字符）
 *   2) 前向算 loss（交叉熵）
 *   3) 反向传播算每个参数的梯度
 *   4) AdamW 更新参数
 */

import { AdamW, clipGradNorm, getLr } from './src/optim.js';
import { GPT, GPTConfig } from './src/model.js';
import { backward, mulScalar, setGradEnabled } from './src/tensor.js';
import { buildConfig, toOutputDir } from './src/args.js';
import { getBatch, loadBin } from './src/dataLoader.js';
import { initPool, shutdownPool } from './src/pool.js';
import { loadCheckpoint, saveCheckpoint } from './src/checkpoint.js';

import fs from 'node:fs';
import { loadMeta } from './src/tokenizer.js';
import { makeRng } from './src/rng.js';
import path from 'node:path';

/* -------------------------------------------------------------------------- */
/* 默认值：和 train.py 顶部的默认值逐项对应（config 文件再覆盖一层）             */
/* -------------------------------------------------------------------------- */
const defaults = {
  out_dir: 'out',
  eval_interval: 2000,
  log_interval: 1,
  eval_iters: 200,
  eval_only: false,
  always_save_checkpoint: true,
  init_from: 'scratch', // 'scratch' | 'resume'

  // data
  dataset: 'openwebtext',
  gradient_accumulation_steps: 1,
  batch_size: 12,
  block_size: 1024,

  // model
  n_layer: 12,
  n_head: 12,
  n_embd: 768,
  dropout: 0.0,
  bias: false,

  // AdamW
  learning_rate: 6e-4,
  max_iters: 600000,
  weight_decay: 1e-1,
  beta1: 0.9,
  beta2: 0.95,
  grad_clip: 1.0,

  // 学习率衰减
  decay_lr: true,
  warmup_iters: 2000,
  lr_decay_iters: 600000,
  min_lr: 6e-5,

  // 系统
  device: 'cpu', // 仅为了兼容 Python 命令行参数，JS 版一直是 CPU
  compile: false, // 同上
  dtype: 'float32',
  seed: 1337,
  workers: null, // 多线程 worker 数：null = 自动（核数-1，最多 8），0 = 单线程
  final_sample_tokens: 120, // 训练结束后顺手生成一段文字看看效果（0 = 关闭）
};

const { cfg, configPath } = await buildConfig(defaults, process.argv.slice(2));
// 产物统一进 output/：--out_dir=foo 这种裸名字也自动变成 output/foo
cfg.out_dir = toOutputDir(cfg.out_dir);

console.log('='.repeat(72));
if (configPath) console.log(`config file: ${configPath}`);
console.log(`dataset: ${cfg.dataset}`);
const tokensPerIter = cfg.gradient_accumulation_steps * cfg.batch_size * cfg.block_size;
console.log(`tokens per iteration will be: ${tokensPerIter.toLocaleString()}`);

fs.mkdirSync(cfg.out_dir, { recursive: true });
const rng = makeRng(cfg.seed); // 对应 torch.manual_seed(1337)

/* -------------------------------------------------------------------------- */
/* 数据                                                                        */
/* -------------------------------------------------------------------------- */
const dataDir = path.join('data', cfg.dataset);
const trainData = loadBin(path.join(dataDir, 'train.bin'));
const valData = loadBin(path.join(dataDir, 'val.bin'));

let metaVocabSize = null;
let tokenizer = null;
const metaPath = path.join(dataDir, 'meta.json');
if (fs.existsSync(metaPath)) {
  const meta = loadMeta(metaPath);
  metaVocabSize = meta.vocabSize;
  tokenizer = meta.tokenizer;
  console.log(`found vocab_size = ${metaVocabSize} (inside ${metaPath})`);
} else {
  console.log(`未找到 ${metaPath}，请先运行 node prepare.js`);
}

/* -------------------------------------------------------------------------- */
/* 模型                                                                        */
/* -------------------------------------------------------------------------- */
const modelArgs = {
  n_layer: cfg.n_layer,
  n_head: cfg.n_head,
  n_embd: cfg.n_embd,
  block_size: cfg.block_size,
  bias: cfg.bias,
  vocab_size: null,
  dropout: cfg.dropout,
};

let model;
let iterNum = 0;
let bestValLoss = 1e9;

if (cfg.init_from === 'scratch') {
  console.log('Initializing a new model from scratch');
  if (metaVocabSize === null) console.log('defaulting to vocab_size of GPT-2 to 50304');
  modelArgs.vocab_size = metaVocabSize ?? 50304;
  model = new GPT(new GPTConfig(modelArgs), rng);
} else if (cfg.init_from === 'resume') {
  const ckptPath = path.join(cfg.out_dir, 'ckpt.json');
  console.log(`Resuming training from ${ckptPath}`);
  const ckpt = loadCheckpoint(ckptPath);
  const saved = ckpt.modelArgs;
  for (const k of ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']) {
    modelArgs[k] = saved[k];
  }
  model = new GPT(new GPTConfig(modelArgs), rng);
  model.loadStateDict(ckpt.stateDict);
  iterNum = ckpt.iterNum;
  bestValLoss = ckpt.bestValLoss;
} else {
  throw new Error(`不支持的 init_from: ${cfg.init_from}`);
}

/* -------------------------------------------------------------------------- */
/* 多线程矩阵乘：把 linear 里的 for 循环拆到多个 CPU 核（结果逐位相同）          */
/*   --workers=0 关闭；不填 = 自动（核数-1，最多 8）                            */
/* -------------------------------------------------------------------------- */
if (cfg.workers !== 0) {
  initPool({
    rows: cfg.gradient_accumulation_steps * cfg.batch_size * cfg.block_size,
    vocab: modelArgs.vocab_size,
    nEmbd: modelArgs.n_embd,
    numWorkers: cfg.workers ?? null,
  });
}

/* -------------------------------------------------------------------------- */
/* 优化器：二维以上参数（权重矩阵、embedding）做 weight decay，一维（bias/LN）不做 */
/* -------------------------------------------------------------------------- */
const decayParams = [];
const noDecayParams = [];
for (const p of model.paramList()) {
  (p.tensor.dim >= 2 ? decayParams : noDecayParams).push(p);
}
const countParams = (arr) => arr.reduce((s, p) => s + p.tensor.data.length, 0);
console.log(`num decayed parameter tensors: ${decayParams.length}, with ${countParams(decayParams).toLocaleString()} parameters`);
console.log(`num non-decayed parameter tensors: ${noDecayParams.length}, with ${countParams(noDecayParams).toLocaleString()} parameters`);

const optimizer = new AdamW(
  [
    { params: decayParams, weightDecay: cfg.weight_decay },
    { params: noDecayParams, weightDecay: 0.0 },
  ],
  { lr: cfg.learning_rate, betas: [cfg.beta1, cfg.beta2] },
);

/* -------------------------------------------------------------------------- */
/* 评估：用 eval_iters 个 batch 的平均 loss，比单个 batch 稳定                  */
/* -------------------------------------------------------------------------- */
function estimateLoss() {
  model.setTraining(false);
  setGradEnabled(false); // no_grad
  const out = {};
  for (const split of ['train', 'val']) {
    const data = split === 'train' ? trainData : valData;
    let sum = 0;
    for (let k = 0; k < cfg.eval_iters; k++) {
      const { x, y } = getBatch(data, cfg.batch_size, cfg.block_size, rng);
      const { loss } = model.forward(x, cfg.batch_size, cfg.block_size, y);
      sum += loss.data[0];
    }
    out[split] = sum / cfg.eval_iters;
  }
  model.setTraining(true);
  setGradEnabled(true);
  return out;
}

/* -------------------------------------------------------------------------- */
/* 训练循环                                                                    */
/* -------------------------------------------------------------------------- */
let { x: X, y: Y } = getBatch(trainData, cfg.batch_size, cfg.block_size, rng);
let t0 = Date.now();
const startTime = t0;
console.log('='.repeat(72));

while (true) {
  // 1) 设置这一轮的学习率
  const lr = cfg.decay_lr ? getLr(iterNum, cfg) : cfg.learning_rate;
  optimizer.setLr(lr);

  // 2) 定期评估 + 保存 checkpoint
  if (iterNum % cfg.eval_interval === 0) {
    const losses = estimateLoss();
    console.log(
      `step ${iterNum}: train loss ${losses.train.toFixed(4)}, val loss ${losses.val.toFixed(4)}`,
    );
    if (losses.val < bestValLoss || cfg.always_save_checkpoint) {
      bestValLoss = losses.val;
      if (iterNum > 0) {
        const ckptPath = path.join(cfg.out_dir, 'ckpt.json');
        console.log(`saving checkpoint to ${cfg.out_dir}`);
        saveCheckpoint(ckptPath, {
          model,
          modelArgs,
          config: cfg,
          iterNum,
          bestValLoss,
        });
      }
    }
  }
  if (iterNum === 0 && cfg.eval_only) break;

  // 3) 前向 + 反向 + 更新（支持梯度累积）
  let lossf = 0;
  for (let micro = 0; micro < cfg.gradient_accumulation_steps; micro++) {
    const { loss } = model.forward(X, cfg.batch_size, cfg.block_size, Y);
    // 梯度累积时把 loss 除掉步数，等价于对大 batch 求平均
    const backpropLoss =
      cfg.gradient_accumulation_steps > 1 ? mulScalar(loss, 1 / cfg.gradient_accumulation_steps) : loss;
    lossf = loss.data[0];
    backward(backpropLoss); // ← 反向传播：把所有参数梯度累加起来

    // 每个 micro step 都换一个新 batch（和 Python 版一样）
    const { x: nx, y: ny } = getBatch(trainData, cfg.batch_size, cfg.block_size, rng);
    X = nx;
    Y = ny;
  }

  // 4) 梯度裁剪 + 优化器更新 + 清空梯度
  if (cfg.grad_clip !== 0.0) clipGradNorm(model.paramList(), cfg.grad_clip);
  optimizer.step();
  optimizer.zeroGrad();

  // 5) 日志
  const t1 = Date.now();
  const dt = (t1 - t0) / 1000;
  t0 = t1;
  if (iterNum % cfg.log_interval === 0) {
    const tokPerSec = dt > 0 ? tokensPerIter / dt : 0;
    console.log(
      `iter ${iterNum}: loss ${lossf.toFixed(4)}, time ${(dt * 1000).toFixed(2)}ms, ` +
        `lr ${lr.toExponential(2)}, ${tokPerSec.toFixed(0)} tok/s`,
    );
  }
  // 纯 JS 比较慢，给个进度条 + 预计剩余时间，免得你不知道要等多久
  if (iterNum > 0 && iterNum % 50 === 0) {
    const elapsed = (Date.now() - startTime) / 1000;
    const eta = (elapsed / iterNum) * (cfg.max_iters - iterNum);
    console.log(
      `  [进度] ${((iterNum / cfg.max_iters) * 100).toFixed(1)}%  ` +
        `已用 ${(elapsed / 60).toFixed(1)} 分钟  预计还需 ${(eta / 60).toFixed(1)} 分钟`,
    );
  }

  iterNum += 1;
  if (iterNum > cfg.max_iters) break;
}

const totalMin = (Date.now() - startTime) / 60000;
console.log('='.repeat(72));
console.log(
  `训练结束：${iterNum - 1} iters, 用时 ${totalMin.toFixed(1)} 分钟, ` +
    `最好 val loss ${bestValLoss.toFixed(4)}`,
);

/* -------------------------------------------------------------------------- */
/* 训练完立刻用内存里的模型说几句话（相当于自动跑一次 sample.py）                 */
/* -------------------------------------------------------------------------- */
if (cfg.final_sample_tokens > 0 && tokenizer) {
  console.log('\n--- 训练后即时生成（temperature=0.8, top_k=200）---');
  const startIds = tokenizer.encode('\n');
  const out = model.generate(startIds, cfg.final_sample_tokens, 0.8, 200);
  console.log(tokenizer.decode(out));
  console.log('---------------');
}

shutdownPool();
