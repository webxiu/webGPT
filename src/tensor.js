/**
 * tensor.js —— 用纯 JavaScript 复刻 PyTorch 的「前向 + 反向传播」机制
 * =====================================================================
 *
 * Python 版之所以能写几十行就训练 GPT，靠的是 PyTorch 的 autograd：
 * 你只写前向公式，框架自动帮你求所有参数的梯度。这里我们把这层机制
 * 用 JS 手写一遍（micrograd 的思路 + 真实 GPT 需要的算子）。
 *
 * 三个概念：
 *   1. Tensor：Float32Array 装数据 + shape + grad（梯度）+ _backward（局部反向函数）
 *   2. 前向：每个算子返回新的 Tensor，同时记下「输入是谁」(_prev) 和
 *      「如何把输出梯度变成输入梯度」(_backward)，于是自动连成一张计算图（DAG）
 *   3. 反向：loss.backward() 先拓扑排序，再按逆序调用每个节点的 _backward，
 *      链式法则把梯度一路累加到最底层的参数上
 *
 * 与 Python 的对应关系：
 *   nn.Linear            -> linear()
 *   F.layer_norm         -> layernorm()
 *   F.gelu               -> gelu()
 *   F.softmax + 因果掩码 + K@V -> attention()
 *   F.cross_entropy      -> crossEntropy()
 *   nn.Embedding         -> embedding()
 *   nn.Dropout           -> dropout()
 *   x + y                -> add()
 *
 * 约定：所有张量都是「行主序」扁平的 2D 张量 [N, C]，N = B*T（batch×序列长度）。
 *       这样每个 token 就是一个长度为 C 的行向量，和 PyTorch 里 view(B*T, C) 完全等价。
 */
import { linearForward, linearBackwardDX, linearBackwardDW } from './kernels.js';
import { getPool } from './pool.js';

// 全局开关：eval / 生成时关掉，省掉建图开销（相当于 torch.no_grad()）
export let gradEnabled = true;
export function setGradEnabled(v) {
  gradEnabled = v;
}

export class Tensor {
  /**
   * @param {Float32Array|number[]} data 扁平数据（行主序）
   * @param {number[]} shape 形状，例如 [N, C]
   * @param {{requiresGrad?: boolean, op?: string}} opts
   */
  constructor(data, shape, opts = {}) {
    this.data = data instanceof Float32Array ? data : new Float32Array(data);
    this.shape = shape;
    this.requiresGrad = !!opts.requiresGrad;
    // 只有需要梯度的张量（参数）才预分配梯度缓冲；中间激活用懒分配
    this.grad = this.requiresGrad ? new Float32Array(this.data.length) : null;
    this._backward = null;
    this._prev = [];
    this.op = opts.op || '';
  }

  get size() {
    return this.data.length;
  }
  get dim() {
    return this.shape.length;
  }
  /** 行数（只对 2D 有意义） */
  get rows() {
    return this.shape[0];
  }
  /** 列数 */
  get cols() {
    return this.shape[1];
  }
  zeroGrad() {
    if (this.grad) this.grad.fill(0);
  }
}

function numel(shape) {
  let n = 1;
  for (const s of shape) n *= s;
  return n;
}

/** 参数张量 */
export function zerosTensor(shape, requiresGrad = true) {
  return new Tensor(new Float32Array(numel(shape)), shape, { requiresGrad });
}

/** 梯度累加：t.grad += g  （对应 PyTorch 里张量梯度是累加而非覆盖这一点） */
function acc(t, g) {
  if (!t || !t.requiresGrad) return;
  if (!t.grad) t.grad = new Float32Array(t.data.length);
  const a = t.grad;
  for (let i = 0; i < a.length; i++) a[i] += g[i];
}

/** 是否需要建图：全局开关打开且至少一个输入需要梯度 */
function needGrad(...tensors) {
  if (!gradEnabled) return false;
  for (const t of tensors) if (t && t.requiresGrad) return true;
  return false;
}

/**
 * 反向传播入口 —— 对应 loss.backward()
 * 1) 先 DFS 收集拓扑序；2) 逆序执行每个节点的 _backward
 */
export function backward(root) {
  const topo = [];
  const visited = new Set();
  (function dfs(t) {
    if (visited.has(t)) return;
    visited.add(t);
    for (const p of t._prev) dfs(p);
    topo.push(t);
  })(root);

  if (!root.grad) root.grad = new Float32Array(root.data.length);
  root.grad.fill(1); // d(loss)/d(loss) = 1

  for (let i = topo.length - 1; i >= 0; i--) {
    const t = topo[i];
    if (t._backward) t._backward();
  }
}

/* ------------------------------------------------------------------ */
/* 1. 全连接层：y = x @ W^T + b                                        */
/*    x:[N,Cin]  W:[Cout,Cin]  b:[Cout]  ->  y:[N,Cout]                */
/*    前向 FLOPs ≈ N*Cin*Cout，是 GPT 里最耗时的部分（占 95%+）          */
/*                                                                     */
/*    具体循环在 kernels.js；若开启了线程池，就由 pool.js 把这三条矩阵乘 */
/*    拆到多个 CPU 核上跑 —— 数学公式完全不变。                          */
/* ------------------------------------------------------------------ */
export function linear(x, W, b = null) {
  const N = x.shape[0];
  const Cin = x.shape[1];
  const Cout = W.shape[0];
  const out = new Float32Array(N * Cout);
  const xd = x.data;
  const wd = W.data;
  const bd = b ? b.data : null;
  const pool = getPool();

  // ---- 前向：y = x @ Wᵀ + b ----
  if (pool && pool.canForward(N, Cin, Cout)) {
    pool.linearForward(xd, N, Cin, Cout, wd, bd, out); // 多核
  } else {
    linearForward(xd, N, Cin, wd, Cout, bd, out, 0, N); // 单核
  }

  const req = needGrad(x, W, b);
  const y = new Tensor(out, [N, Cout], { requiresGrad: req, op: 'linear' });

  if (req) {
    y._prev = b ? [x, W, b] : [x, W];
    y._backward = () => {
      const dy = y.grad;
      // dX = dY @ W            （形状 [N,Cout] @ [Cout,Cin]）
      if (x.requiresGrad) {
        const dx = new Float32Array(N * Cin);
        if (pool && pool.canBackward(N, Cin, Cout)) {
          pool.linearBackwardDX(dy, N, Cin, Cout, wd, dx); // 多核
        } else {
          linearBackwardDX(dy, N, Cout, wd, Cin, dx, 0, N); // 单核
        }
        acc(x, dx);
      }
      // dW = dY^T @ X          （形状 [Cout,N] @ [N,Cin]）
      if (W.requiresGrad) {
        const dW = new Float32Array(Cout * Cin);
        if (pool && pool.canBackward(N, Cin, Cout)) {
          pool.linearBackwardDW(dy, N, Cin, Cout, xd, dW); // 多核
        } else {
          linearBackwardDW(dy, N, Cout, xd, Cin, dW, 0, Cout); // 单核
        }
        acc(W, dW);
      }
      // dB = 按行求和(dY)
      if (b && b.requiresGrad) {
        const db = new Float32Array(Cout);
        for (let n = 0; n < N; n++) {
          const dyO = n * Cout;
          for (let o = 0; o < Cout; o++) db[o] += dy[dyO + o];
        }
        acc(b, db);
      }
    };
  }
  return y;
}

/* ------------------------------------------------------------------ */
/* 2. 残差连接：x = x + f(x)                                           */
/* ------------------------------------------------------------------ */
export function add(a, b) {
  const out = new Float32Array(a.data.length);
  for (let i = 0; i < out.length; i++) out[i] = a.data[i] + b.data[i];
  const req = needGrad(a, b);
  const y = new Tensor(out, a.shape, { requiresGrad: req, op: 'add' });
  if (req) {
    y._prev = [a, b];
    y._backward = () => {
      acc(a, y.grad); // d(a+b)/da = 1
      acc(b, y.grad);
    };
  }
  return y;
}

/** 标量乘：y = x * s（训练里用来给 loss 除以梯度累积步数） */
export function mulScalar(x, s) {
  const out = new Float32Array(x.data.length);
  for (let i = 0; i < out.length; i++) out[i] = x.data[i] * s;
  const req = needGrad(x);
  const y = new Tensor(out, x.shape, { requiresGrad: req, op: 'mul_scalar' });
  if (req) {
    y._prev = [x];
    y._backward = () => {
      const dx = new Float32Array(x.data.length);
      for (let i = 0; i < dx.length; i++) dx[i] = y.grad[i] * s;
      acc(x, dx);
    };
  }
  return y;
}

/* ------------------------------------------------------------------ */
/* 3. LayerNorm：y = (x - mean) / sqrt(var + eps) * w + b               */
/*    逐行做归一化（每个 token 的 128 维向量各自归一化）                  */
/* ------------------------------------------------------------------ */
export function layernorm(x, weight, bias = null, eps = 1e-5) {
  const N = x.shape[0];
  const C = x.shape[1];
  const out = new Float32Array(N * C);
  const xhat = new Float32Array(N * C); // 存下来，反向要用
  const rstd = new Float32Array(N); // 每行的 1/sqrt(var+eps)
  const xd = x.data;
  const wd = weight.data;
  const bd = bias ? bias.data : null;

  for (let n = 0; n < N; n++) {
    const off = n * C;
    let mean = 0;
    for (let c = 0; c < C; c++) mean += xd[off + c];
    mean /= C;
    let v = 0;
    for (let c = 0; c < C; c++) {
      const d = xd[off + c] - mean;
      v += d * d;
    }
    v /= C; // PyTorch layer_norm 用有偏方差（除以 C）
    const r = 1 / Math.sqrt(v + eps);
    rstd[n] = r;
    for (let c = 0; c < C; c++) {
      const h = (xd[off + c] - mean) * r;
      xhat[off + c] = h;
      out[off + c] = h * wd[c] + (bd ? bd[c] : 0);
    }
  }

  const req = needGrad(x, weight, bias);
  const y = new Tensor(out, [N, C], { requiresGrad: req, op: 'layernorm' });

  if (req) {
    y._prev = bias ? [x, weight, bias] : [x, weight];
    y._backward = () => {
      const dy = y.grad;
      const dx = new Float32Array(N * C);
      const dW = new Float32Array(C);
      const dB = new Float32Array(C);
      for (let n = 0; n < N; n++) {
        const off = n * C;
        // dxhat = dy * w
        let s1 = 0; // sum(dxhat)
        let s2 = 0; // sum(dxhat * xhat)
        for (let c = 0; c < C; c++) {
          const g = dy[off + c];
          const dxh = g * wd[c];
          s1 += dxh;
          s2 += dxh * xhat[off + c];
          if (weight.requiresGrad) dW[c] += g * xhat[off + c];
          if (bias && bias.requiresGrad) dB[c] += g;
        }
        // 标准 LayerNorm 反向公式
        const r = rstd[n];
        for (let c = 0; c < C; c++) {
          const dxh = dy[off + c] * wd[c];
          dx[off + c] = r * (dxh - s1 / C - (xhat[off + c] * s2) / C);
        }
      }
      acc(x, dx);
      if (weight.requiresGrad) acc(weight, dW);
      if (bias && bias.requiresGrad) acc(bias, dB);
    };
  }
  return y;
}

/* ------------------------------------------------------------------ */
/* 4. GELU 激活（nn.GELU() 的精确版：0.5x(1+erf(x/sqrt(2)))）           */
/* ------------------------------------------------------------------ */
function erf(x) {
  // Abramowitz & Stegun 7.1.26，最大误差 ~1.5e-7
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    t *
    (0.254829592 +
      t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return sign * (1 - y * Math.exp(-ax * ax));
}

const INV_SQRT2 = 1 / Math.sqrt(2);
const INV_SQRT_2PI = 1 / Math.sqrt(2 * Math.PI);

export function gelu(x) {
  const out = new Float32Array(x.data.length);
  const xd = x.data;
  for (let i = 0; i < xd.length; i++) {
    out[i] = 0.5 * xd[i] * (1 + erf(xd[i] * INV_SQRT2));
  }
  const req = needGrad(x);
  const y = new Tensor(out, x.shape, { requiresGrad: req, op: 'gelu' });
  if (req) {
    y._prev = [x];
    y._backward = () => {
      const dx = new Float32Array(xd.length);
      for (let i = 0; i < xd.length; i++) {
        const v = xd[i];
        // d/dx [0.5x(1+erf(x/√2))] = 0.5(1+erf(x/√2)) + x·φ(x)
        const cdf = 0.5 * (1 + erf(v * INV_SQRT2));
        const pdf = Math.exp(-0.5 * v * v) * INV_SQRT_2PI;
        dx[i] = y.grad[i] * (cdf + v * pdf);
      }
      acc(x, dx);
    };
  }
  return y;
}

/* ------------------------------------------------------------------ */
/* 5. 因果自注意力（整个 GPT 最难的地方）                               */
/*                                                                     */
/*   q,k,v: [B*T, C]，C = n_head * head_size                          */
/*   softmax(QK^T/√hs  +  下三角掩码) V                                */
/*   把 n_head 个头切开，每个头独立在 hs 维空间里做注意力               */
/* ------------------------------------------------------------------ */
export function attention(q, k, v, nHead, B, T) {
  const C = q.shape[1];
  const hs = C / nHead;
  const scale = 1 / Math.sqrt(hs);
  const N = B * T;
  const out = new Float32Array(N * C);
  // 保存每个 (b,h,t) 的注意力权重，反向必须复用（O(B*nh*T*T) 内存）
  const probs = new Float32Array(B * nHead * T * T);
  const qd = q.data;
  const kd = k.data;
  const vd = v.data;

  for (let b = 0; b < B; b++) {
    for (let h = 0; h < nHead; h++) {
      const hoff = h * hs;
      const pBase = (b * nHead + h) * T * T;
      for (let t = 0; t < T; t++) {
        const rowT = (b * T + t) * C + hoff;
        const sBase = pBase + t * T;
        // ---- 1) s[u] = q_t · k_u / sqrt(hs)，u 只取 <= t（因果掩码：看不到未来）----
        let mx = -Infinity;
        for (let u = 0; u <= t; u++) {
          const rowU = (b * T + u) * C + hoff;
          let s = 0;
          for (let j = 0; j < hs; j++) s += qd[rowT + j] * kd[rowU + j];
          s *= scale;
          probs[sBase + u] = s;
          if (s > mx) mx = s;
        }
        // u > t 的位置天然是 0（Float32Array 初始值），等价于 masked_fill(-inf) 后 softmax = 0
        // ---- 2) softmax（数值稳定版：先减最大值）----
        let sum = 0;
        for (let u = 0; u <= t; u++) {
          const e = Math.exp(probs[sBase + u] - mx);
          probs[sBase + u] = e;
          sum += e;
        }
        const inv = 1 / sum;
        for (let u = 0; u <= t; u++) probs[sBase + u] *= inv;
        // ---- 3) y_t = Σ_u p[u] * v_u ----
        const outT = (b * T + t) * C + hoff;
        for (let u = 0; u <= t; u++) {
          const p = probs[sBase + u];
          if (p === 0) continue;
          const rowU = (b * T + u) * C + hoff;
          for (let j = 0; j < hs; j++) out[outT + j] += p * vd[rowU + j];
        }
      }
    }
  }

  const req = needGrad(q, k, v);
  const y = new Tensor(out, [N, C], { requiresGrad: req, op: 'attention' });
  if (!req) return y;

  y._prev = [q, k, v];
  y._backward = () => {
    const dy = y.grad;
    const dq = new Float32Array(N * C);
    const dk = new Float32Array(N * C);
    const dv = new Float32Array(N * C);
    const dp = new Float32Array(T); // 每个 t 复用：dP[u] = dy_t · v_u

    for (let b = 0; b < B; b++) {
      for (let h = 0; h < nHead; h++) {
        const hoff = h * hs;
        const pBase = (b * nHead + h) * T * T;
        for (let t = 0; t < T; t++) {
          const rowT = (b * T + t) * C + hoff;
          const sBase = pBase + t * T;
          // dP[u] = Σ_j dy_t[j] * v_u[j]
          let dot = 0;
          for (let u = 0; u <= t; u++) {
            const rowU = (b * T + u) * C + hoff;
            let s = 0;
            for (let j = 0; j < hs; j++) s += dy[rowT + j] * vd[rowU + j];
            dp[u] = s;
            dot += probs[sBase + u] * s;
          }
          // softmax 的反向：dS[u] = p[u] * (dP[u] - Σ_u' p[u'] dP[u'])
          for (let u = 0; u <= t; u++) {
            const p = probs[sBase + u];
            const dS = p * (dp[u] - dot);
            const rowU = (b * T + u) * C + hoff;
            // dQ_t += dS * k_u * scale
            for (let j = 0; j < hs; j++) dq[rowT + j] += dS * scale * kd[rowU + j];
            // dK_u += dS * q_t * scale
            for (let j = 0; j < hs; j++) dk[rowU + j] += dS * scale * qd[rowT + j];
            // dV_u += p * dy_t
            if (p !== 0) for (let j = 0; j < hs; j++) dv[rowU + j] += p * dy[rowT + j];
          }
        }
      }
    }
    acc(q, dq);
    acc(k, dk);
    acc(v, dv);
  };
  return y;
}

/* ------------------------------------------------------------------ */
/* 6. 通道切片：qkv = [q | k | v] 三块拼在一起的，这里切出来             */
/*    对应 Python 的 q, k, v = self.c_attn(x).split(n_embd, dim=2)      */
/* ------------------------------------------------------------------ */
export function sliceCols(x, start, count) {
  const N = x.shape[0];
  const C = x.shape[1];
  const out = new Float32Array(N * count);
  for (let n = 0; n < N; n++) {
    for (let c = 0; c < count; c++) out[n * count + c] = x.data[n * C + start + c];
  }
  const req = needGrad(x);
  const y = new Tensor(out, [N, count], { requiresGrad: req, op: 'slice_cols' });
  if (req) {
    y._prev = [x];
    y._backward = () => {
      const dx = new Float32Array(N * C);
      const dy = y.grad;
      for (let n = 0; n < N; n++) {
        for (let c = 0; c < count; c++) dx[n * C + start + c] += dy[n * count + c];
      }
      acc(x, dx);
    };
  }
  return y;
}

/* ------------------------------------------------------------------ */
/* 7. 词嵌入查表：nn.Embedding —— 第 i 行就是第 i 个 token 的向量        */
/*    反向是「把梯度散播回对应的行」（因为同一行可能被多次查到，所以用 +=）*/
/* ------------------------------------------------------------------ */
export function embedding(weight, idx) {
  const V = weight.shape[0];
  const C = weight.shape[1];
  const N = idx.length;
  const out = new Float32Array(N * C);
  const wd = weight.data;
  for (let n = 0; n < N; n++) {
    const row = idx[n];
    if (row < 0 || row >= V) throw new Error(`token id 越界: ${row} (vocab=${V})`);
    out.set(wd.subarray(row * C, row * C + C), n * C);
  }
  const req = needGrad(weight);
  const y = new Tensor(out, [N, C], { requiresGrad: req, op: 'embedding' });
  if (req) {
    y._prev = [weight];
    y._backward = () => {
      const dW = new Float32Array(V * C);
      const dy = y.grad;
      for (let n = 0; n < N; n++) {
        const row = idx[n] * C;
        for (let c = 0; c < C; c++) dW[row + c] += dy[n * C + c];
      }
      acc(weight, dW);
    };
  }
  return y;
}

/* ------------------------------------------------------------------ */
/* 8. Dropout：训练时随机丢弃一部分神经元并按 1/(1-p) 放大               */
/*    对应 nn.Dropout(p)；p = 0 时直接返回输入（本项目的配置就是 0）    */
/* ------------------------------------------------------------------ */
export function dropout(x, p, training, rng) {
  if (!training || p === 0) return x;
  const scale = 1 / (1 - p);
  const out = new Float32Array(x.data.length);
  const mask = new Float32Array(x.data.length);
  for (let i = 0; i < out.length; i++) {
    mask[i] = rng.next() >= p ? scale : 0;
    out[i] = x.data[i] * mask[i];
  }
  const req = needGrad(x);
  const y = new Tensor(out, x.shape, { requiresGrad: req, op: 'dropout' });
  if (req) {
    y._prev = [x];
    y._backward = () => {
      const dx = new Float32Array(x.data.length);
      for (let i = 0; i < dx.length; i++) dx[i] = y.grad[i] * mask[i];
      acc(x, dx);
    };
  }
  return y;
}

/* ------------------------------------------------------------------ */
/* 9. 交叉熵损失：F.cross_entropy(logits, targets)                     */
/*    loss = mean(-log softmax(logits)[target])                        */
/*    这是语言模型的训练目标：让「下一个正确字符」的概率尽量大           */
/* ------------------------------------------------------------------ */
export function crossEntropy(logits, targets) {
  const N = logits.shape[0];
  const V = logits.shape[1];
  const ld = logits.data;
  const lse = new Float32Array(N);
  let total = 0;
  let count = 0;

  for (let n = 0; n < N; n++) {
    const off = n * V;
    let mx = -Infinity;
    for (let v = 0; v < V; v++) if (ld[off + v] > mx) mx = ld[off + v];
    let s = 0;
    for (let v = 0; v < V; v++) s += Math.exp(ld[off + v] - mx);
    const l = mx + Math.log(s);
    lse[n] = l;
    const t = targets[n];
    if (t >= 0) {
      // ignore_index = -1 时跳过（和 PyTorch 一致）
      total += l - ld[off + t];
      count++;
    }
  }

  const req = needGrad(logits);
  const y = new Tensor(new Float32Array([total / count]), [1], {
    requiresGrad: req,
    op: 'cross_entropy',
  });
  if (req) {
    y._prev = [logits];
    y._backward = () => {
      const g = y.grad[0];
      const dl = new Float32Array(N * V);
      const denom = count;
      for (let n = 0; n < N; n++) {
        const off = n * V;
        const t = targets[n];
        if (t < 0) continue;
        const inv = 1 / denom;
        for (let v = 0; v < V; v++) {
          // dL/dlogits = (softmax - onehot) / N
          dl[off + v] = (Math.exp(ld[off + v] - lse[n]) - (v === t ? 1 : 0)) * inv * g;
        }
      }
      acc(logits, dl);
    };
  }
  return y;
}

/* ------------------------------------------------------------------ */
/* 10. 生成时用的小工具（不需要梯度）                                   */
/* ------------------------------------------------------------------ */
/** 原地 softmax（返回归一化后的概率） */
export function softmaxInPlace(arr, n) {
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (arr[i] > mx) mx = arr[i];
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(arr[i] - mx);
    arr[i] = e;
    sum += e;
  }
  const inv = 1 / sum;
  for (let i = 0; i < n; i++) arr[i] *= inv;
  return arr;
}

/** top-k 过滤：只保留最大的 k 个值，其余置为 -Infinity（对应 torch.topk 之后的 masked_fill） */
export function topKFilter(arr, n, k) {
  if (!k || k <= 0 || k >= n) return arr;
  const sorted = Float32Array.from(arr.subarray(0, n)).sort();
  const threshold = sorted[n - k]; // 第 k 大的值
  for (let i = 0; i < n; i++) if (arr[i] < threshold) arr[i] = -Infinity;
  return arr;
}
