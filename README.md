# webGPT —— 用纯 JavaScript 重写 nanoGPT

这个项目把你给的三条 Python 命令，用**纯 JavaScript（只有 Node 标准库，零依赖）**重写了一遍：

| Python（nanoGPT） | JS（本项目） |
| --- | --- |
| `python data/shakespeare_char/prepare.py` | `node prepare.js` |
| `python sample.py --out_dir=out-shakespeare-char` | `node sample.js --out_dir=out-shakespeare-char` |
| `python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0` | `node train.js config/train_shakespeare_char.js --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0` |

命令行参数的解析规则也和 nanoGPT 的 `configurator.py` 一样：**第一个不带 `--` 的参数是配置文件，其余 `--key=value` 覆盖配置项**。
（`--device`、`--compile` 这类只对 PyTorch 有意义的参数会被接受但忽略，这样命令可以原样照抄。）

项目里**没有 tensorflow.js，也没有任何矩阵库**。矩阵乘法、LayerNorm、注意力、softmax、交叉熵，以及**反向传播的全套导数**，全部是手写的 `for` 循环。这样做的目的就是：看到 GPT 训练到底在算什么。

---

## 1. 快速开始

```bash
cd E:\develop\server\python\webGPT

node prepare.js       # 1) 文本 -> token id（train.bin / val.bin / meta.json）
node gradcheck.js     # 2) 体检：校验手写反向传播的梯度是否正确（几秒钟）
node train.js config/train_shakespeare_char.js --eval_iters=20 --log_interval=1 \
  --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 \
  --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
node sample.js --out_dir=out-shakespeare-char     # 3) 用训练好的权重生成文本
```

几个好用的附加命令：

```bash
node bench.js --n_layer=4 --n_head=4 --n_embd=128 --block_size=64 --batch_size=12 --vocab_size=2204
# 只测前向+反向的算力（ms/iter、GFLOP/s），调 kernel 时用

npm run train:quick   # 200 iter 的小跑，十来分钟就能看到「像中文但还不通顺」的输出
```

> 数据从哪来：`data/shakespeare_char/input.txt` 不存在时，`node prepare.js` 会从作者的仓库下载
> `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`
> （1,115,394 字符，词表 65）。想换成别的语料：`node prepare.js --input=某本书.pdf`，
> 或 `node prepare.js --url=https://.../xxx.txt`。

---

## 2. 时间预期（重要）

纯 JS **单线程**大约 **1.6 GFLOP/s**，PyTorch CPU 多线程是 20~40 GFLOP/s。

不过 Node 有 `worker_threads`，可以把矩阵乘拆到多个 CPU 核上（本项目默认开启，原理见 **4.6**）。用你给的那组超参（词表 2204、block 64、batch 12、4 层 128 维），在 i5-14400（16 线程）上实测：

| 线程设置 | 每 iter | 2000 iter 总时长 | 相对单核 |
| --- | --- | --- | --- |
| `--workers=0`（单线程） | 3.44 s | ≈ 1.9 小时 | 1.0x |
| `--workers=4` | 1.09 s | ≈ 36 分钟 | 3.2x |
| **默认（自动 8 workers）** | **0.83 s** | **≈ 28 分钟** | **4.1x** |
| `--workers=12` | 0.76 s | ≈ 25 分钟 | 4.5x |

（单线程 → 8 workers 是 1.52 → 6.29 GFLOP/s，约 4 倍。核再多收益就不明显了，因为同步和内存带宽成了瓶颈。）

想更快：调小 `--block_size` / `--batch_size` / `--n_layer`，或者把 `--eval_iters` 从 20 降到 5（评估本身也要跑 40 次前向）。
训练过程中每 50 iter 会打一行 `[进度] x% 已用 X 分钟 预计还需 Y 分钟`，看那行最准。

---

## 3. 目录结构与「Python → JS」对照

```
webGPT/
├── prepare.js                 ← data/shakespeare_char/prepare.py
├── train.js                   ← train.py
├── sample.js                  ← sample.py
├── gradcheck.js               ← 新增：数值梯度校验反向传播
├── bench.js                   ← bench.py
├── config/
│   └── train_shakespeare_char.js   ← config/train_shakespeare_char.py
├── data/shakespeare_char/     ← 数据集（input.txt / train.bin / val.bin / meta.json）
├── src/
│   ├── tensor.js              ← torch 的 autograd + 各种算子（本项目的心脏）
│   ├── kernels.js             ← linear 的三个矩阵乘 kernel（纯 for 循环，单核/多核共用）
│   ├── pool.js                ← 多线程调度：SharedArrayBuffer + 工作窃取
│   ├── worker.js              ← worker 线程入口（跑 kernels.js，不复制数据）
│   ├── model.js               ← model.py（GPT / Block / CausalSelfAttention / MLP）
│   ├── optim.js               ← torch.optim.AdamW + clip_grad_norm_ + get_lr
│   ├── dataLoader.js          ← train.py 里的 get_batch()
│   ├── tokenizer.js           ← prepare.py 里的 encode/decode + meta
│   ├── checkpoint.js          ← torch.save / torch.load
│   ├── rng.js                 ← torch.manual_seed / randn / randint / multinomial
│   └── args.js                ← configurator.py
└── out-shakespeare-char/ckpt.json   ← 训练产物（权重 + 配置 + 进度）
```

逐个算子对照：

| PyTorch | src/tensor.js |
| --- | --- |
| `x @ W.T + b` / `nn.Linear` | `linear(x, W, b)` |
| `F.layer_norm(x, (C,), w, b, 1e-5)` | `layernorm(x, w, b, 1e-5)` |
| `F.gelu(x)` | `gelu(x)` |
| `softmax(QKᵀ/√d + 因果掩码) @ V` | `attention(q, k, v, nHead, B, T)` |
| `F.cross_entropy(logits, targets)` | `crossEntropy(logits, targets)` |
| `nn.Embedding` | `embedding(weight, idx)` |
| `nn.Dropout(p)` | `dropout(x, p, training, rng)` |
| `x + y` | `add(a, b)` |
| `loss.backward()` | `backward(loss)` |
| `torch.no_grad()` | `setGradEnabled(false)` |

---

## 4. 原理：一次训练迭代到底发生了什么

### 4.1 数据：把文本变成「预测下一个字符」的题

```
"床前明月光"  ->  ids [117, 662, 1420, 331, 88]
x = ids[0 : block]          y = ids[1 : block+1]
   ↑ 输入（上文）                ↑ 标签（每个位置的下一个字符）
```

`get_batch()` 在 train.bin 里随机找个起点，切一段连续的 `block_size` 个 token 当输入，再切右移一位的当标签。`batch_size=12` 就是同时处理 12 段。所以一次迭代喂给模型的 token 数是 `12 × 64 = 768`。

### 4.2 前向：一行行形状变换（B=12, T=64, C=128, V=2204）

```
idx                [B*T]        = [768]          768 个 token id
tok_emb = wte[idx] [B*T, C]     = [768, 128]     token 向量（可学习）
pos_emb = wpe[pos] [B*T, C]     = [768, 128]     位置向量（可学习）
x = tok_emb+pos_emb

重复 n_layer = 4 次（每个 Block）：
  ┌─────────────────────────────────────────────────────────────┐
  │ h = LayerNorm(x)                                            │
  │ qkv = h @ Wqkvᵀ              [768, 3C] = [768, 384]         │
  │ q,k,v = qkv 沿通道切成 3 块   [768, 128] 各一块               │
  │ y = softmax(QKᵀ/√32 + 掩码)·V   每个头 32 维，共 4 个头        │
  │ x = x + y @ Wprojᵀ           ← 残差连接                       │
  │ h = LayerNorm(x)                                            │
  │ h = GELU(h @ Wfcᵀ)           [768, 512]  中间层放大 4 倍      │
  │ x = x + h @ Wprojᵀ           ← 残差连接                       │
  └─────────────────────────────────────────────────────────────┘

x = LayerNorm(x)
logits = x @ wteᵀ              [768, 2204]    ← 注意用的是 wte 的转置（权重共享）
loss = 交叉熵(logits, y)                      一个标量，目标 ~0
```

三个值得注意的细节：

1. **因果掩码**：位置 `t` 只能看 `0..t`，`t` 之后的位置在 softmax 前被置成 `-∞`（在 `attention()` 里体现为循环上界是 `t`）。
2. **权重共享**：`lm_head` 的权重就是 `wte`（`model.py` 里 `wte.weight = lm_head.weight`）。所以 embedding 的梯度会同时收到「输入查表」和「输出投影」两路贡献，`acc()` 的累加语义正好处理这件事。
3. **为什么除以 √head_size**：点积随维度增长，除以 `√32` 才能让 softmax 的输入方差稳定在 1 附近，否则会变成 one-hot、梯度消失。

### 4.3 反向：为什么必须手写

PyTorch 里 `loss.backward()` 会遍历计算图，自动调用每个算子的反向公式。JS 里没有这张图，所以 `src/tensor.js` 自己建了一张：

```js
// 每个算子返回一个新 Tensor，同时登记：
y._prev = [x, W];            // 输入是谁（用来拓扑排序）
y._backward = () => { ... };  // 输出梯度 -> 输入梯度（链式法则的一环）
```

`backward(loss)` 就是：DFS 收集拓扑序 → 逆序执行 `_backward()` → 梯度一路累加到参数上。

最难的三个反向公式（都在 `src/tensor.js` 里，可以对着推）：

- **LayerNorm**：`dx = rstd/C · (C·dxhat − Σdxhat − xhat·Σ(dxhat·xhat))`
- **softmax（在 attention 内部）**：把 `dP` 变成 `dS = P ⊙ (dP − Σᵤ PᵤdPᵤ)`
- **注意力**：`dQ = dS·K/√d`、`dK = dSᵀ·Q/√d`、`dV = Pᵀ·dY`

推错了不会报错，只会「loss 降不下去」。所以给了 `gradcheck.js`：用数值微分 `(L(p+ε) − L(p−ε)) / 2ε` 去核对解析梯度（它只调用前向，不需要任何推导）。当前抽查 118 个分量，最大相对误差 ~1e-2（float32 精度极限内）。

### 4.4 更新：AdamW

```js
m = β1·m + (1-β1)·g            // 一阶动量（梯度的滑动平均）
v = β2·v + (1-β2)·g²           // 二阶动量（梯度平方的滑动平均）
p -= lr·m̂/(√v̂ + ε)            // 每个参数有自己的自适应步长
p -= lr·wd·p                   // 解耦的 weight decay（只对 ≥2 维的权重矩阵做）
```

`optim.js` 还会做两件训练稳定性相关的事：

- **梯度裁剪**：所有参数梯度合成一个 L2 范数，超过 `grad_clip=1.0` 就整体等比缩小（防止个别 batch 梯度爆炸）。
- **学习率调度**：前 `warmup_iters=100` 步线性升温，之后 cosine 衰减到 `min_lr`。你给的命令里 `lr_decay_iters=2000 = max_iters`，即整个训练刚好走完一次 cosine。

### 4.5 生成：自回归采样

```js
for (i = 0; i < max_new_tokens; i++) {
  logits = model(tokens.slice(-block_size))      // 只看最后 block_size 个字符
  logits /= temperature                          // <1 更保守，>1 更随机
  top_k(logits, 200)                             // 只留概率最高的 200 个候选
  probs = softmax(logits)
  tokens.push(multinomial(probs))                // 按概率抽一个，喂回输入
}
```

这就是 GPT「续写」的全部机制：**一次只预测一个字符，然后把预测结果当成输入继续预测**。
所以字符级 GPT 的记忆只有 `block_size=64` 个字符——它不可能保持长距离一致，这也是为什么输出会「像中文但胡说」。

### 4.6 让这几个 for 循环吃满所有 CPU 核

单线程时你的 i5-14400 只有 1 个核在跑（任务管理器里看得最清楚），3.3 s/iter。JS 本身没有多线程的 `for` 循环，
唯一的办法是 **worker_threads**（真线程，不是 async 协程）。难点不在开线程，在**怎么共享数据**：

- ❌ 普通 `Float32Array` 传给 worker 会被**复制**：一次矩阵乘就要复制几 MB，比算还慢。
- ✅ 用 `SharedArrayBuffer`（SAB）：所有线程看到同一块内存，零复制。

具体做法（[src/pool.js](file:///E:/develop/server/python/webGPT/src/pool.js)）：

```
主线程:  x/W 拷进共享缓冲 -> postMessage(任务描述: 6 个整数) -> 自己也抢一块干活
worker:  收到任务 -> 从共享缓冲读数据 -> 算自己那几行 -> 写回共享缓冲 -> Atomics.add 报到
主线程:  Atomics.wait 睡觉，直到所有线程报到 -> 结果拷回普通数组
```

两个关键设计：

1. **按「输出行」切分**。三条矩阵乘的输出行之间完全独立：
   - 前向 `out[n,:] = x[n,:] @ Wᵀ`：切 n
   - `dx[n,:] = dy[n,:] @ W`：切 n
   - `dW[o,:] = Σ_n dy[n,o]·x[n,:]`：切 o（**注意：不用做归约**，每行只由一个线程写）
2. **工作窃取**（`Atomics.add(ctrl, 0, 1)` 抢块号）。因为 i5-14400 是 6 个 P 核 + 4 个 E 核，
   E 核慢得多，静态均分会让快的线程先干完干等；抢一块算一块就能自动负载均衡。

因为每个输出元素的**求和顺序和单线程完全一样**，所以并行结果和单线程**逐位相同**（不是「误差很小」，是 `diff = 0`）。
`node gradcheck.js` 里有一项专门验证这件事：

```
✅ 并行一致性 (4 workers): loss 差 0.00e+0, 梯度不一致分量 0 个, 最大差 0.00e+0
```

控制方式：

```bash
node train.js ...                    # 默认自动（核数-1，最多 8）
node train.js ... --workers=12       # 指定线程数
node train.js ... --workers=0        # 关掉并行，看单核基线（对照用）
node bench.js --workers=0 ; node bench.js --workers=8   # 直接对比算力
```

小提示：`--workers` 加上主线程，实际占用 `workers+1` 个线程。开到 16 收益已经很小（同步 + 内存带宽成瓶颈），
而且会把机器占满、影响你干别的事。

---

## 5. 和 Python 版的差异

| 项 | nanoGPT | webGPT |
| --- | --- | --- |
| 数值精度 | float32 / bfloat16 / fp16 | 只有 float32（Float32Array） |
| 设备 | cuda / cpu / mps | 只有 CPU（所以 `--device` 被忽略） |
| 加速 | `torch.compile`、Flash Attention、MKL 多线程 | `worker_threads` 多线程矩阵乘（见 4.6）；`attention()` 仍是手写朴素实现 |
| 元数据 | `meta.pkl`（pickle） | `meta.json` |
| checkpoint | `ckpt.pt`（torch.save） | `ckpt.json`（权重 base64 + 配置 + 进度） |
| 多卡 / wandb / GradScaler | 有 | 无（单机、无日志服务） |
| `state_dict` | `lm_head.weight` 和 `wte.weight` 都出现（共享同一块内存） | 只存 `transformer.wte.weight` |
| resume 恢复 | 连优化器动量一起恢复 | 只恢复权重和进度（动量重新累积） |
| GELU | `nn.GELU()`（erf 精确版） | 同（用 A&S 7.1.26 近似 erf，误差 ~1e-7） |
| dropout | 支持 | 支持（本配置 `dropout=0`，所以等于没开） |

---

## 6. 实测结果（`out-demo/` 就是这样跑出来的）

200 iter（单线程约 12 分钟；8 workers 约 3 分钟）训练日志：

```
number of parameters: 1.07M (含 wpe: 1.08M)
num decayed parameter tensors: 18, with 1,076,736 parameters
num non-decayed parameter tensors: 9, with 1,152 parameters

step 0:   train loss 7.6970, val loss 7.6907
step 50:  train loss 6.2566, val loss 6.2864
step 100: train loss 5.4476, val loss 5.5473
step 150: train loss 5.0696, val loss 5.0725
step 200: train loss 4.8735, val loss 5.0202
```

`step 0` 的 loss ≈ 7.70 ≈ `ln(2204)`，正是「词表 2204 个字符上完全随机猜」的理论值——说明数据切分、位置编码、交叉熵都是对的。

训练 200 步后 `node sample.js --out_dir=out-demo` 的输出（节选）：

```
     ”    34
 所要一个时候，
  我们
          ”
4     当有年的，很去后，我年说：“他不不能
   果如果，我”         告答的所以大的所就是人自己方的的时候，我，曾说一样样的一
个人的人正是，我们到他道是我们。
```

它已经学会了：中文的字、标点（`“”．`）、换行缩进、以及「我们 / 如果 / 时候 / 有一个」这类高频词搭配——但还不会表达意思。
这就是 val loss ≈ 5.0（困惑度 `e^5 ≈ 148`）的水平：模型只是在模仿局部统计规律。
把 `max_iters` 跑到 2000 以上，loss 会继续降到 3.x，句子结构会明显更像样。

想立刻自己看效果，不用等两小时：

```bash
node sample.js --out_dir=out-demo --num_samples=2 --max_new_tokens=200
```

> `out-*/` 和 `data/**.bin` 都在 `.gitignore` 里（权重每个 5.6 MB，数据集能用 `node prepare.js` 重新生成），
> 所以新克隆的仓库里没有 `out-demo`，训练一次就有了。

---

## 7. 读代码的顺序建议


1. `prepare.js` —— 理解「字符 ↔ 整数」和 `x / y` 是怎么切出来的（10 分钟）
2. `src/tensor.js` 的 `Tensor` + `backward()` + `linear()` —— 理解计算图和链式法则（核心）
3. `src/kernels.js` —— 那三个矩阵乘的纯循环；`linear()` 调的就是它（代码很短，先看这个再看并行）
4. `src/model.js` 的 `forward()` 和 `_block()` —— 对着上面的形状表看数据怎么流动
5. `src/tensor.js` 的 `attention()` —— 一半代码是前向，一半是反向，注释里写了每个循环在算什么
6. `src/pool.js` + `src/worker.js` —— 多线程怎么把 kernel 拆到多个核上（可选，不影响理解 GPT 本身）
7. `train.js` 的主循环 —— 就是「取 batch → 前向 → 反向 → 更新」重复 2000 次
8. `sample.js` —— 自回归采样

看完之后再回头看 `model.py`，你会发现 PyTorch 版能那么短，是因为 `loss.backward()` 帮你做掉了本项目 `tensor.js` 里那 600 行的事。
