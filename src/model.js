/**
 * model.js —— GPT 语言模型（逐行对应 nanoGPT 的 model.py）
 *
 * Python                                  JS
 * --------------------------------------  ---------------------------------
 * class LayerNorm                         this._ln(x, layerNorm)
 * class CausalSelfAttention               this._attention(x, layer, B, T)
 * class MLP                               this._mlp(x, layer)
 * class Block                             this._block(x, layer, B, T)
 * class GPT                               class GPT
 * GPT.generate                            GPT.generate
 *
 * 所有参数都是 Tensor（requiresGrad = true），名字和 PyTorch 的 state_dict 对齐，
 * 方便你把它和 python 版的 ckpt 对照着看。
 */

import {
  Tensor,
  add,
  attention,
  crossEntropy,
  dropout,
  embedding,
  gelu,
  gradEnabled,
  layernorm,
  linear,
  setGradEnabled,
  sliceCols,
  softmaxInPlace,
  topKFilter,
  zerosTensor,
} from './tensor.js';

export class GPTConfig {
  constructor(opts = {}) {
    this.block_size = 1024; // 上下文长度（多少个字符）
    this.vocab_size = 50304; // 词表大小
    this.n_layer = 12; // Transformer 层数
    this.n_head = 12; // 注意力头数
    this.n_embd = 768; // 隐藏维度
    this.dropout = 0.0;
    this.bias = true; // Linear / LayerNorm 是否带 bias（GPT-2 是 true）
    Object.assign(this, opts);
  }
}

export class GPT {
  constructor(config, rng) {
    if (config.n_embd % config.n_head !== 0) {
      throw new Error('n_embd 必须能被 n_head 整除');
    }
    this.config = config;
    this.rng = rng;
    this.training = true;
    /** @type {{name: string, tensor: Tensor}[]} */
    this.params = [];

    const C = config.n_embd;
    const L = config.n_layer;
    const V = config.vocab_size;

    // ---- transformer.wte / wpe：token 嵌入 + 位置嵌入 ----
    this.wte = this._param('transformer.wte.weight', [V, C], 0.02);
    this.wpe = this._param('transformer.wpe.weight', [config.block_size, C], 0.02);

    // ---- n_layer 个 Block ----
    this.h = [];
    const projStd = 0.02 / Math.sqrt(2 * L); // GPT-2 论文：残差投影用更小的初始化
    for (let l = 0; l < L; l++) {
      const p = `transformer.h.${l}.`;
      this.h.push({
        ln_1: this._layerNorm(p + 'ln_1', C),
        attn: {
          c_attn: this._linear(p + 'attn.c_attn', C, 3 * C, 0.02),
          c_proj: this._linear(p + 'attn.c_proj', C, C, projStd),
        },
        ln_2: this._layerNorm(p + 'ln_2', C),
        mlp: {
          c_fc: this._linear(p + 'mlp.c_fc', C, 4 * C, 0.02),
          c_proj: this._linear(p + 'mlp.c_proj', 4 * C, C, projStd),
        },
      });
    }

    // ---- 最后的 LayerNorm ----
    this.ln_f = this._layerNorm('transformer.ln_f', C);

    // ---- lm_head 与 wte 权重共享（weight tying），所以不重复注册参数 ----
    // 对应 Python: self.transformer.wte.weight = self.lm_head.weight
    console.log(
      `number of parameters: ${(this.numParams() / 1e6).toFixed(2)}M ` +
        `(含 wpe: ${((this.numParams(false) / 1e6).toFixed(2))}M)`
    );
  }

  /* ---------------- 参数创建 ---------------- */

  _param(name, shape, std) {
    const t = zerosTensor(shape, true);
    for (let i = 0; i < t.data.length; i++) t.data[i] = this.rng.normal(0, std);
    this.params.push({ name, tensor: t });
    return t;
  }

  _linear(name, inDim, outDim, std) {
    // PyTorch 的 nn.Linear 权重形状是 [out, in]，这里保持一致（便于对应 state_dict）
    const w = this._param(name + '.weight', [outDim, inDim], std);
    const b = this.config.bias ? zerosTensor([outDim], true) : null;
    if (b) this.params.push({ name: name + '.bias', tensor: b });
    return { w, b };
  }

  _layerNorm(name, ndim) {
    const w = zerosTensor([ndim], true);
    w.data.fill(1); // LayerNorm 的 γ 初始化为 1
    this.params.push({ name: name + '.weight', tensor: w });
    let b = null;
    if (this.config.bias) {
      b = zerosTensor([ndim], true);
      this.params.push({ name: name + '.bias', tensor: b });
    }
    return { w, b };
  }

  /* ---------------- 计数 ---------------- */

  numParams(nonEmbedding = true) {
    let n = 0;
    for (const { tensor } of this.params) n += tensor.data.length;
    if (nonEmbedding) n -= this.wpe.data.length; // 和 Python 一样扣掉位置嵌入
    return n;
  }

  /* ---------------- 前向 ---------------- */

  /**
   * @param {Int32Array} idx token id，长度 B*T，行主序（第 b 个样本占 T 个）
   * @param {number} B batch size
   * @param {number} T 序列长度
   * @param {Int32Array|null} targets 下一个 token 的标签（训练时给，推理时 null）
   */
  forward(idx, B, T, targets = null) {
    const cfg = this.config;
    const N = B * T;
    if (T > cfg.block_size) throw new Error(`序列长度 ${T} 超过 block_size ${cfg.block_size}`);

    // 1) 词嵌入 + 位置嵌入：x = wte[idx] + wpe[pos]
    let x = embedding(this.wte, idx);
    const pos = new Int32Array(N);
    for (let n = 0; n < N; n++) pos[n] = n % T; // 每个样本都从位置 0 开始
    const posEmb = embedding(this.wpe, pos);
    x = add(x, posEmb);
    x = dropout(x, cfg.dropout, this.training, this.rng);

    // 2) n_layer 个 Transformer Block
    for (const layer of this.h) x = this._block(x, layer, B, T);

    // 3) 最后的 LayerNorm
    x = this._ln(x, this.ln_f);

    if (targets) {
      // 训练：所有位置都要算 logits 和交叉熵
      const logits = linear(x, this.wte, null); // lm_head 权重 = wte（权重共享）
      const loss = crossEntropy(logits, targets);
      return { logits, loss };
    }

    // 推理：只需要最后一个位置的 logits（对应 Python 的 x[:, [-1], :]）
    const C = cfg.n_embd;
    const last = new Float32Array(B * C);
    for (let b = 0; b < B; b++) {
      const row = (b * T + (T - 1)) * C;
      last.set(x.data.subarray(row, row + C), b * C);
    }
    const xLast = new Tensor(last, [B, C]);
    const logits = linear(xLast, this.wte, null);
    return { logits, loss: null };
  }

  _ln(x, ln) {
    return layernorm(x, ln.w, ln.b, 1e-5);
  }

  /** 对应 nn.MultiheadAttention 的手写版（CausalSelfAttention） */
  _attention(x, layer, B, T) {
    const C = this.config.n_embd;
    const nh = this.config.n_head;
    // qkv = c_attn(x)  -> [N, 3C]，然后按通道切成 q/k/v 三块
    const qkv = linear(x, layer.attn.c_attn.w, layer.attn.c_attn.b);
    const q = sliceCols(qkv, 0, C);
    const k = sliceCols(qkv, C, C);
    const v = sliceCols(qkv, 2 * C, C);
    // 因果自注意力
    let y = attention(q, k, v, nh, B, T);
    // 输出投影
    y = linear(y, layer.attn.c_proj.w, layer.attn.c_proj.b);
    return dropout(y, this.config.dropout, this.training, this.rng);
  }

  /** 前馈网络：Linear -> GELU -> Linear */
  _mlp(x, layer) {
    let y = linear(x, layer.mlp.c_fc.w, layer.mlp.c_fc.b); // C -> 4C
    y = gelu(y);
    y = linear(y, layer.mlp.c_proj.w, layer.mlp.c_proj.b); // 4C -> C
    return dropout(y, this.config.dropout, this.training, this.rng);
  }

  /** Block：两个残差（pre-LN 结构） */
  _block(x, layer, B, T) {
    x = add(x, this._attention(this._ln(x, layer.ln_1), layer, B, T));
    x = add(x, this._mlp(this._ln(x, layer.ln_2), layer));
    return x;
  }

  /* ---------------- 生成 ---------------- */

  /**
   * 自回归采样：一次生成 1 个 token，喂回输入，循环 maxNewTokens 次。
   * @param {number[]} idx 起始 token 序列
   */
  generate(idx, maxNewTokens, temperature = 1.0, topK = null) {
    const cfg = this.config;
    const tokens = Array.from(idx);
    const wasTraining = this.training;
    const wasGrad = gradEnabled;
    this.training = false; // 关掉 dropout
    setGradEnabled(false); // 相当于 torch.no_grad()：不建计算图

    const V = cfg.vocab_size;
    const row = new Float32Array(V);
    for (let i = 0; i < maxNewTokens; i++) {
      // 上下文超长就截断到 block_size（对应 idx[:, -block_size:]）
      const cond =
        tokens.length > cfg.block_size ? tokens.slice(tokens.length - cfg.block_size) : tokens;
      const { logits } = this.forward(Int32Array.from(cond), 1, cond.length, null);
      row.set(logits.data.subarray(0, V));

      // 1) 温度：<1 更保守，>1 更随机
      if (temperature !== 1.0) for (let v = 0; v < V; v++) row[v] /= temperature;
      // 2) top-k：只保留概率最大的 k 个候选
      if (topK) topKFilter(row, V, topK);
      // 3) softmax -> 概率
      softmaxInPlace(row, V);
      // 4) 按概率抽样（对应 torch.multinomial）
      tokens.push(this.rng.multinomial(row));
    }

    this.training = wasTraining;
    setGradEnabled(wasGrad);
    return tokens;
  }

  /* ---------------- 存取 ---------------- */

  stateDict() {
    const out = {};
    for (const { name, tensor } of this.params) out[name] = tensor;
    return out;
  }

  loadStateDict(sd) {
    for (const { name, tensor } of this.params) {
      const src = sd[name];
      if (!src) throw new Error(`checkpoint 缺少参数: ${name}`);
      if (src.length !== tensor.data.length) {
        throw new Error(
          `参数 ${name} 形状不匹配: checkpoint ${src.length} vs 模型 ${tensor.data.length}`
        );
      }
      tensor.data.set(src);
    }
  }

  /** 参数列表（优化器要用），dim>=2 的才做 weight decay */
  paramList() {
    return this.params;
  }

  setTraining(mode) {
    this.training = mode;
  }
}
