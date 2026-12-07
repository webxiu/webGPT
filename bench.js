/**
 * bench.js —— 对应 nanoGPT 的 bench.py
 *
 * 只测「前向 + 反向」的纯计算时间（不含数据加载），用来观察 JS 引擎的算力上限，
 * 也方便你改完 kernel 后对比优化效果。
 *
 * 用法：
 *   node bench.js                 # 默认就是你那条训练命令的形状（4L 4H 128D, block 64, batch 12, vocab 2204）
 *   node bench.js --workers=0     # 关掉多线程，看单核基线
 *   node bench.js --workers=8     # 指定 8 个 worker 线程
 *   node bench.js --n_layer=6 --n_head=6 --n_embd=384 --block_size=256 --batch_size=64
 */

import { GPT, GPTConfig } from './src/model.js';
import { backward, setGradEnabled } from './src/tensor.js';

import { buildConfig } from './src/args.js';
import { initPool, shutdownPool } from './src/pool.js';
import { makeRng } from './src/rng.js';

const { cfg } = await buildConfig(
  {
    n_layer: 4,
    n_head: 4,
    n_embd: 128,
    block_size: 64,
    batch_size: 12,
    vocab_size: 2204,
    bias: false,
    dropout: 0.0,
    warmup: 2,
    iters: 5,
    workers: null, // null = 自动（核数-1，最多 8）；0 = 单线程
  },
  process.argv.slice(2),
);

const rng = makeRng(1337);
const model = new GPT(new GPTConfig(cfg), rng);
model.setTraining(true);

const N = cfg.batch_size * cfg.block_size;

// 开线程池：告诉它最大规模，好一次性分配够共享内存
if (cfg.workers !== 0) {
  initPool({ rows: N, vocab: cfg.vocab_size, nEmbd: cfg.n_embd, numWorkers: cfg.workers ?? null });
}

const x = new Int32Array(N);
const y = new Int32Array(N);
for (let i = 0; i < N; i++) {
  x[i] = rng.randint(cfg.vocab_size);
  y[i] = rng.randint(cfg.vocab_size);
}

const step = () => {
  setGradEnabled(true);
  const { loss } = model.forward(x, cfg.batch_size, cfg.block_size, y);
  backward(loss);
  for (const { tensor } of model.paramList()) tensor.zeroGrad();
  return loss.data[0];
};

for (let i = 0; i < cfg.warmup; i++) step();

const t0 = Date.now();
for (let i = 0; i < cfg.iters; i++) step();
const dt = (Date.now() - t0) / 1000 / cfg.iters;

const tokens = N;
// 粗略 FLOPs 估算：6 * N_params * tokens（前向+反向）+ 注意力项
const params = model.numParams();
const flopsPerToken = 6 * params + 12 * cfg.n_layer * cfg.n_head * (cfg.n_embd / cfg.n_head) * cfg.block_size;
const gflops = (flopsPerToken * tokens) / 1e9 / dt;

console.log(
  `\n${cfg.n_layer}L ${cfg.n_head}H ${cfg.n_embd}D block=${cfg.block_size} batch=${cfg.batch_size} ` +
    `vocab=${cfg.vocab_size} bias=${cfg.bias} dropout=${cfg.dropout}`,
);
console.log(`${(dt * 1000).toFixed(0)} ms / iter  ≈ ${gflops.toFixed(2)} GFLOP/s  (${tokens} tokens/iter)`);

shutdownPool();
