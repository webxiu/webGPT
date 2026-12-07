/**
 * rng.js —— 确定性随机数（对应 Python 里的 torch.manual_seed / torch.randn / torch.randint / torch.multinomial）
 *
 * 为什么自己写？
 *   1. Math.random() 不能设置种子，实验无法复现；
 *   2. 我们需要正态分布（初始化权重）和「按概率多项式采样」（生成文本时抽下一个 token）。
 */

export class Rng {
  constructor(seed = 1337) {
    this.state = seed >>> 0;
  }

  /** 均匀分布 [0, 1)，算法 mulberry32 */
  next() {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** 整数 [0, n) —— 对应 torch.randint(n, (1,)) */
  randint(n) {
    return Math.floor(this.next() * n);
  }

  /** 标准正态 —— 对应 torch.randn()，Box-Muller 变换 */
  randn() {
    let u = 0;
    while (u === 0) u = this.next(); // log(0) 会炸
    const v = this.next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  /** 正态分布 N(mean, std^2) —— 对应 torch.nn.init.normal_(t, mean, std) */
  normal(mean, std) {
    return mean + std * this.randn();
  }

  /**
   * 按概率分布抽一个下标 —— 对应 torch.multinomial(probs, 1)
   * probs 必须是「已经归一化」的概率（和为 1）。
   */
  multinomial(probs) {
    const r = this.next();
    let acc = 0;
    for (let i = 0; i < probs.length; i++) {
      acc += probs[i];
      if (r < acc) return i;
    }
    // 浮点误差兜底：返回最后一个非零概率的位置
    for (let i = probs.length - 1; i >= 0; i--) if (probs[i] > 0) return i;
    return 0;
  }
}

export function makeRng(seed) {
  return new Rng(seed);
}
