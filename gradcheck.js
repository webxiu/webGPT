/**
 * gradcheck.js —— 手写反向传播的「体检脚本」
 *
 * 手写梯度最大的风险是「某个算子的导数推错了」，而它不会报错，只会让 loss 降不下去。
 * 校验方法：数值微分
 *
 *     ∂L/∂p ≈ ( L(p + ε) - L(p - ε) ) / (2ε)
 *
 * 它不需要任何数学推导（只调用前向），所以可以拿来核对我们的解析梯度。
 * 运行：node gradcheck.js
 */

import { GPT, GPTConfig } from './src/model.js';
import { backward, setGradEnabled } from './src/tensor.js';
import { initPool, shutdownPool } from './src/pool.js';

import { makeRng } from './src/rng.js';

// 一个极小的模型：4 层变 1 层、n_embd=8，几毫秒就能跑完一次前向
const cfg = new GPTConfig({
  block_size: 4,
  vocab_size: 11,
  n_layer: 1,
  n_head: 2,
  n_embd: 8,
  dropout: 0.0,
  bias: true, // 打开 bias，把 bias 的梯度也一起验了
});

const rng = makeRng(1234);
const model = new GPT(cfg, rng);
const B = 2;
const T = cfg.block_size;

// 构造一个固定的 (x, y) 样本对
const x = new Int32Array(B * T);
const y = new Int32Array(B * T);
for (let i = 0; i < x.length; i++) {
  x[i] = rng.randint(cfg.vocab_size);
  y[i] = rng.randint(cfg.vocab_size);
}

const forwardLoss = () => {
  setGradEnabled(false);
  const { loss } = model.forward(x, B, T, y);
  setGradEnabled(true);
  return loss.data[0];
};

// 1) 解析梯度
setGradEnabled(true);
const { loss } = model.forward(x, B, T, y);
backward(loss);
const analyticLoss = loss.data[0];
const analytic = new Map();
for (const { name, tensor } of model.paramList()) {
  analytic.set(name, Float32Array.from(tensor.grad));
}

// 1.5) 并行一致性：同一份模型走多线程矩阵乘，结果必须和单线程逐位相同
//      （如果不同，说明并行版的 kernel 写错了，后面的数值校验也就没意义了）
{
  const pool = initPool({
    rows: B * T,
    vocab: cfg.vocab_size,
    nEmbd: cfg.n_embd,
    numWorkers: 4,
    minMacs: 0, // 强制全部走并行分支（这个模型太小，默认阈值会把它过滤掉）
  });
  for (const { tensor } of model.paramList()) tensor.zeroGrad();
  const r2 = model.forward(x, B, T, y);
  backward(r2.loss);

  let diffCount = 0;
  let maxDiff = 0;
  for (const { name, tensor } of model.paramList()) {
    const a = analytic.get(name);
    for (let i = 0; i < a.length; i++) {
      const d = Math.abs(a[i] - tensor.grad[i]);
      if (d > 0) diffCount++;
      if (d > maxDiff) maxDiff = d;
    }
  }
  const lossDiff = Math.abs(analyticLoss - r2.loss.data[0]);
  console.log(
    `${diffCount === 0 && lossDiff === 0 ? '✅' : '❌'} 并行一致性 (${pool.numWorkers} workers): ` +
      `loss 差 ${lossDiff.toExponential(2)}, 梯度不一致分量 ${diffCount} 个, 最大差 ${maxDiff.toExponential(2)}`,
  );
  shutdownPool();
  for (const { tensor } of model.paramList()) tensor.zeroGrad();
  if (diffCount !== 0 || lossDiff !== 0) process.exit(1);
}

// 2) 数值梯度（只抽查每个张量的若干个位置，省时间）
//    eps 取 3e-3：
//      - 太大（1e-2，相对权重 0.02 就是 50%）会被二阶截断误差污染；
//      - 太小会被 float32 的舍入噪声淹没（loss 的 ulp 约 2e-7，除以 2eps 就是噪声地板）。
const eps = 3e-3;
let worst = 0;
let worstName = '';
let checked = 0;
let failures = 0;
const SAMPLES_PER_TENSOR = 6;

for (const { name, tensor } of model.paramList()) {
  const p = tensor.data;
  const g = analytic.get(name);
  const stride = Math.max(1, Math.floor(p.length / SAMPLES_PER_TENSOR));
  for (let i = 0; i < p.length; i += stride) {
    const orig = p[i];
    p[i] = orig + eps;
    const lp = forwardLoss();
    p[i] = orig - eps;
    const lm = forwardLoss();
    p[i] = orig;

    const numeric = (lp - lm) / (2 * eps);
    const a = g[i];
    const diff = Math.abs(a - numeric);
    // 容差 = 绝对项（float32 数值噪声）+ 相对项（数值微分的二阶截断误差）
    const tol = 1e-4 + 2e-2 * Math.abs(numeric);
    checked++;
    if (diff > tol && Math.max(Math.abs(a), Math.abs(numeric)) > 1e-5) {
      failures++;
      console.log(
        `  ✗ ${name}[${i}] 解析=${a.toExponential(4)} 数值=${numeric.toExponential(4)} diff=${diff.toExponential(2)}`,
      );
    }
    // 只在两个值都有意义时才统计相对误差（否则 0 附近的相对误差没有意义）
    if (Math.max(Math.abs(a), Math.abs(numeric)) > 1e-3) {
      const rel = diff / Math.max(1e-6, Math.abs(a) + Math.abs(numeric));
      if (rel > worst) {
        worst = rel;
        worstName = `${name}[${i}]`;
      }
    }
  }
}

console.log(`\n检查了 ${checked} 个梯度分量，最大相对误差 ${worst.toExponential(2)} (${worstName})`);
if (failures === 0) {
  console.log('✅ 反向传播正确：解析梯度与数值梯度一致');
  process.exit(0);
} else {
  console.log(`❌ 有 ${failures} 个分量不匹配，说明某个算子的反向公式写错了`);
  process.exit(1);
}
