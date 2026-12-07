/**
 * optim.js —— AdamW 优化器 + 梯度裁剪 + 学习率调度
 * 对应 Python: torch.optim.AdamW / clip_grad_norm_ / 手写 get_lr
 */

export class AdamW {
  /**
   * @param {{params: {name:string, tensor:import('./tensor.js').Tensor}[], weightDecay:number}[]} groups
   * @param {{lr:number, betas:[number,number], eps?:number}} opts
   */
  constructor(groups, { lr = 1e-3, betas = [0.9, 0.95], eps = 1e-8 } = {}) {
    this.groups = groups;
    this.betas = betas;
    this.eps = eps;
    this.t = 0;
    // 每个参数一份 m（一阶动量）和 v（二阶动量），和 PyTorch 的 state 一样
    for (const g of groups) {
      g.lr = g.lr ?? lr;
      for (const p of g.params) {
        p.m = new Float32Array(p.tensor.data.length);
        p.v = new Float32Array(p.tensor.data.length);
      }
    }
  }

  setLr(lr) {
    for (const g of this.groups) g.lr = lr;
  }

  /** 取第一个参数组的学习率（训练日志用） */
  get lr() {
    return this.groups[0].lr;
  }

  step() {
    this.t += 1;
    const [b1, b2] = this.betas;
    const bc1 = 1 - Math.pow(b1, this.t);
    const bc2 = 1 - Math.pow(b2, this.t);
    const eps = this.eps;

    for (const g of this.groups) {
      const lr = g.lr;
      const wd = g.weightDecay ?? 0;
      for (const { tensor, m, v } of g.params) {
        const p = tensor.data;
        const gr = tensor.grad;
        if (!gr) continue;
        for (let i = 0; i < p.length; i++) {
          const gi = gr[i];
          m[i] = b1 * m[i] + (1 - b1) * gi;
          v[i] = b2 * v[i] + (1 - b2) * gi * gi;
          const mHat = m[i] / bc1;
          const vHat = v[i] / bc2;
          // 解耦权重衰减：先乘性缩小参数（PyTorch AdamW 的做法）
          if (wd !== 0) p[i] -= lr * wd * p[i];
          p[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
        }
      }
    }
  }

  zeroGrad() {
    for (const g of this.groups) for (const p of g.params) p.tensor.zeroGrad();
  }

  /** 梯度全局范数（调试用） */
  gradNorm() {
    let s = 0;
    for (const g of this.groups) {
      for (const { tensor } of g.params) {
        if (!tensor.grad) continue;
        for (let i = 0; i < tensor.grad.length; i++) s += tensor.grad[i] * tensor.grad[i];
      }
    }
    return Math.sqrt(s);
  }
}

/**
 * 梯度裁剪：所有参数梯度合起来的 L2 范数超过 maxNorm 就整体等比缩小
 * 对应 torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
 */
export function clipGradNorm(params, maxNorm) {
  let s = 0;
  for (const { tensor } of params) {
    if (!tensor.grad) continue;
    const g = tensor.grad;
    for (let i = 0; i < g.length; i++) s += g[i] * g[i];
  }
  const totalNorm = Math.sqrt(s);
  if (totalNorm > maxNorm && totalNorm > 0) {
    const scale = maxNorm / (totalNorm + 1e-6);
    for (const { tensor } of params) {
      if (!tensor.grad) continue;
      const g = tensor.grad;
      for (let i = 0; i < g.length; i++) g[i] *= scale;
    }
  }
  return totalNorm;
}

/**
 * 学习率调度：线性 warmup + cosine 衰减（nanoGPT 原版逻辑）
 *   1) it < warmup_iters        : lr 从 0 线性升到 learning_rate
 *   2) it > lr_decay_iters      : 固定 min_lr
 *   3) 其余                      : cosine 从 learning_rate 衰减到 min_lr
 */
export function getLr(it, { learning_rate, warmup_iters, lr_decay_iters, min_lr }) {
  if (it < warmup_iters) return (learning_rate * (it + 1)) / (warmup_iters + 1);
  if (it > lr_decay_iters) return min_lr;
  const decayRatio = (it - warmup_iters) / (lr_decay_iters - warmup_iters);
  const coeff = 0.5 * (1.0 + Math.cos(Math.PI * decayRatio));
  return min_lr + coeff * (learning_rate - min_lr);
}
