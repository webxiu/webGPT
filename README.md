# webGPT —— 用纯 JavaScript 重写 nanoGPT

> 把 nanoGPT 用**纯 JavaScript**重写了一遍：只有 Node 标准库，没有 PyTorch、没有 tensorflow.js、没有任何矩阵库。
> 模型结构、默认超参、配置文件格式、命令行规则全部与上游一致，但矩阵乘、LayerNorm、注意力、softmax、交叉熵
> 以及**整套反向传播**都是手写的 `for` 循环——目的就是把「GPT 训练到底在算什么」摊开来看。

## 上游 / 致谢

| 项 | 说明 |
| --- | --- |
| **原作者仓库** | **[karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)**（Andrej Karpathy，MIT License）——模型、训练流程、`configurator.py` 的参数规则、默认超参都来自这里 |
| 语料 | [karpathy/char-rnn](https://github.com/karpathy/char-rnn) 的 `tinyshakespeare`，`node prepare.js` 会自动下载 |
| 本项目与它的关系 | 不是 fork，也没有搬运 Python 代码，而是**逐文件对照重写**；每个 JS 文件头都标了对应的 `.py`（见第 4 节目录树） |
| 读完后的建议 | 回去看原版会非常顺：原版 `loss.backward()` 那一行，在本项目里展开成了 `src/tensor.js` 的几百行手写导数 |
| 唯一第三方依赖 | [pdfjs-dist](https://github.com/mozilla/pdf.js)，只用于网页上传 `.pdf` 时抽文本；不装也能跑（退化为内置解析） |

**章节**：1. 快速开始 · 2. 网页控制台 · 3. 时间预期 · 4. 目录结构 · 5. 原理（一次迭代到底发生了什么） · 6. 和 Python 版的差异 · 7. 实测结果 · 8. 读代码顺序 · 9. 常见问题

下面三条 Python 命令，在这个仓库里一一对应：

| Python（nanoGPT） | JS（本项目） |
| --- | --- |
| `python data/shakespeare_char/prepare.py` | `node prepare.js` |
| `python sample.py --out_dir=out-shakespeare-char` | `node sample.js --out_dir=output/shakespeare_char` |
| `python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0` | `node train.js config/train_shakespeare_char.js --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0` |

命令行参数的解析规则也和 nanoGPT 的 `configurator.py` 一样：**第一个不带 `--` 的参数是配置文件，其余 `--key=value` 覆盖配置项**。
（`--device`、`--compile` 这类只对 PyTorch 有意义的参数会被接受但忽略，这样命令可以原样照抄。）

项目里**没有 tensorflow.js，也没有任何矩阵库**：矩阵乘、LayerNorm、注意力、softmax、交叉熵和全部反向传播都是手写的 `for` 循环。

**在 nanoGPT 之外，这个仓库还做了这些**：

| 能力 | 说明 |
| --- | --- |
| 网页控制台 | `npm run web` 起一个本地服务：上传文件 → 建词表 → 训练 → 生成，日志实时推送（第 2 节） |
| 任意文档变语料 | `.txt / .md / .docx / .doc / .pdf` 都能直接喂，内置 docx 解压、PDF 解析、GBK / UTF-16 回退（`src/extract.js`） |
| 数据集按内容隔离 | 上传的文件按 `sha256` 建目录 `data/<文件名>__<hash前10位>/`，同名不同内容不会互相覆盖，历史数据都还在 |
| 乱码拦截 | 文件本身就是乱码（编码在转换时已丢失）时直接拒收并说明原因，不会让人白训一场 |
| 多线程矩阵乘 | `worker_threads` + `SharedArrayBuffer` + 工作窃取，8 线程约 4 倍加速，结果与单线程**逐位相同**（见 5.6） |
| 随机 / 可复现 | 网页采样默认每次换随机种子；填了 seed 就能复现同一段文本 |

---

## 1. 快速开始

两条路，任选一条。

### A. 网页控制台（推荐，不用记命令）

```bash
cd E:\develop\server\python\webGPT
npm install        # 只为可选依赖 pdfjs-dist（不装也能跑，PDF 会退化为内置解析）
npm run web        # 默认 http://127.0.0.1:5178 ，会自动打开浏览器
```

左边从上到下就是四步：**上传文件 → Prepare 建词表 → Train 开始训练 → Sample 生成文本**；
右边控制台是实时日志（就是子进程的 stdout/stderr，和命令行里看到的一字不差）。细节见第 2 节。

### B. 命令行（和 nanoGPT 一一对应）

```bash
cd E:\develop\server\python\webGPT

node prepare.js       # 1) 文本 -> token id（train.bin / val.bin / meta.json）
node gradcheck.js     # 2) 体检：校验手写反向传播的梯度是否正确（几秒钟）
node train.js config/train_shakespeare_char.js --eval_iters=20 --log_interval=1 \
  --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 \
  --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
node sample.js --out_dir=output/shakespeare_char     # 3) 用训练好的权重生成文本
```

几个好用的附加命令：

```bash
node bench.js --n_layer=4 --n_head=4 --n_embd=128 --block_size=64 --batch_size=12 --vocab_size=65
# 只测前向+反向的算力（ms/iter、GFLOP/s），调 kernel 时用

npm run train:quick   # 200 iter 的小跑，几分钟就能看到「像样但还不通顺」的输出
npm run prep          # = node prepare.js
npm run sample        # = node sample.js --out_dir=output/shakespeare_char
```

> 数据从哪来：`data/shakespeare_char/input.txt` 不存在时，`node prepare.js` 会从上游仓库下载
> `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`
> （1,115,394 字符，词表 65）。想换成自己的语料：
> `node prepare.js 我的数据集 --input=某本书.pdf`（`.txt/.md/.docx/.doc/.pdf` 都行），
> 或 `node prepare.js --url=https://.../xxx.txt`。
> 抽出来的正文会存成 `input.txt`，原件另存为 `source.<ext>`，两者都在 `data/我的数据集/` 里。

---

## 2. 网页控制台（推荐）

`npm run web` 起的是一个**零依赖的本地服务**（`server.js`，`node:http` + SSE），训练逻辑一行都没改：
每个按钮就是在 `child_process.spawn` 一个 `node prepare.js / train.js / sample.js`，
再把子进程的 stdout / stderr 实时推到页面上。所以网页里看到的日志、报错、进度和命令行**完全一致**。

### 2.1 四步走

1. **上传文件**（拖拽或点选）：`.txt / .md / .docx / .doc / .pdf`，单文件上限 40 MB。
   服务端用 `src/extract.js` 抽正文，成功后上面「数据集」列表里多出一项并自动选中。
2. **Prepare · 建词表**：把 `input.txt` 变成 `train.bin / val.bin / meta.json`，日志里会打印字符数、词表大小、token 数。
3. **Train · 开始训练**：点一次跑一轮（可随时 Stop），再点会从 `ckpt.json` 续训（`init_from=resume`）。
4. **Sample · 生成文本**：从所选目录的 `ckpt.json` 生成，输出在「结果」标签页。

### 2.2 数据集怎么存（同名不覆盖）

```
data/
└── 人性的弱点__ba7450a012/     ← 文件名 + 内容 sha256 前 10 位
    ├── source.pdf             ← 你上传的原件
    ├── input.txt              ← 抽出来的正文（训练真正用的就是它）
    ├── dataset.json           ← hash、格式、字符数、词表大小、警告
    ├── train.bin / val.bin    ← prepare 生成
    └── meta.json
```

- **同一份文件**再传一次：目录和 hash 完全一样，日志会提示「和之前的文件内容完全一致，已复用原数据集」，旧的 `.bin` 保留，不会白跑一遍 prepare。
- **同名但内容不同**：两个目录、两个 hash，互不覆盖，列表里都在，选中哪个练哪个。
- 训练产物统一在 `output/<数据集目录>/`（例：`output/人性的弱点__ba7450a012`），和 `data/` 同级、目录名一一对应，
  根目录不再散着一个个 `out-*`。列表里已经训练过的数据集，
  选中时输出目录会自动填成 `output/<数据集目录>`，所以「再点训练」是续训，而不是从零重来。
- 每个数据集后面的徽标直接告诉你状态：`待 prepare` / `已建词表` / `已训练 N`。

### 2.3 乱码不会白练一场

上传时会先判断正文是不是「编码已经丢失」的乱码（C1 控制符、西欧重音字符占比过高，汉字几乎没有）：
是的话直接拒收，并提示换 `.pdf` / `.docx` 原件或 UTF-8 的 `.txt`。`Prepare` 和命令行也会二次拦截。
PDF 走 pdfjs 抽文本，中文正常；内置的内容流解析只作兜底。

### 2.4 采样：随机还是可复现

- `seed` 留空 → 每次随机，同一个模型点两次「生成」得到不同文本
- 填了 `seed` → 固定种子，可复现；日志里会打出这次用的 `--seed=xxx`，想重放就填回去
- 想更发散：`temperature` 调大（>1）或 `top_k` 调大；想更保守就反过来

### 2.5 端口和环境变量

```bash
npm run web                  # http://127.0.0.1:5178
PORT=8080 npm run web        # 换端口
NO_OPEN=1 npm run web        # 不自动打开浏览器
```

> Windows PowerShell 里要写成 `$env:PORT=8080; npm run web`，不支持 `PORT=8080 cmd` 这种前缀写法。

## 3. 时间预期（重要）

纯 JS **单线程**大约 **1.6 GFLOP/s**，PyTorch CPU 多线程是 20~40 GFLOP/s。

不过 Node 有 `worker_threads`，可以把矩阵乘拆到多个 CPU 核上（本项目默认开启，原理见 **5.6**）。用一组小模型超参（词表 2204、block 64、batch 12、4 层 128 维），在 i5-14400（16 线程）上实测：

| 线程设置 | 每 iter | 2000 iter 总时长 | 相对单核 |
| --- | --- | --- | --- |
| `--workers=0`（单线程） | 3.44 s | ≈ 1.9 小时 | 1.0x |
| `--workers=4` | 1.09 s | ≈ 36 分钟 | 3.2x |
| **默认（自动 8 workers）** | **0.83 s** | **≈ 28 分钟** | **4.1x** |
| `--workers=12` | 0.76 s | ≈ 25 分钟 | 4.5x |

（单线程 → 8 workers 是 1.52 → 6.29 GFLOP/s，约 4 倍。核再多收益就不明显了，因为同步和内存带宽成了瓶颈。）

> 这组数字是词表 2204 的语料跑的；换成默认的 tinyshakespeare（词表 65）、同样的 block/batch，每 iter 会更快（词表小，最后那个投影和交叉熵都变小了）。

想更快：调小 `--block_size` / `--batch_size` / `--n_layer`，或者把 `--eval_iters` 从 20 降到 5（评估本身也要跑 40 次前向）。
训练过程中每 50 iter 会打一行 `[进度] x% 已用 X 分钟 预计还需 Y 分钟`，看那行最准。

---

## 4. 目录结构与「Python → JS」对照

```
webGPT/
├── server.js                  ← 网页控制台：静态托管 + 子进程 + SSE（上游没有）
├── public/                    ← 前端三件套（原生 JS，无构建步骤）
│   ├── index.html
│   ├── app.js
│   └── style.css
├── prepare.js                 ← data/shakespeare_char/prepare.py
├── train.js                   ← train.py
├── sample.js                  ← sample.py
├── gradcheck.js               ← 新增：数值梯度校验反向传播
├── bench.js                   ← bench.py
├── config/
│   └── train_shakespeare_char.js   ← config/train_shakespeare_char.py
├── data/<数据集>/             ← input.txt / train.bin / val.bin / meta.json / dataset.json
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
│   ├── extract.js             ← 新增：txt/md/docx/doc/pdf → 纯文本 + 乱码判定
│   └── args.js                ← configurator.py
└── output/<数据集目录>/ckpt.json ← 训练产物（权重 + 配置 + 进度），目录名和 data/ 一一对应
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

## 5. 原理：一次训练迭代到底发生了什么

### 5.1 数据：把文本变成「预测下一个字符」的题

```
"床前明月光"  ->  ids [117, 662, 1420, 331, 88]
x = ids[0 : block]          y = ids[1 : block+1]
   ↑ 输入（上文）                ↑ 标签（每个位置的下一个字符）
```

`get_batch()` 在 train.bin 里随机找个起点，切一段连续的 `block_size` 个 token 当输入，再切右移一位的当标签。`batch_size=12` 就是同时处理 12 段。所以一次迭代喂给模型的 token 数是 `12 × 64 = 768`。

### 5.2 前向：一行行形状变换（B=12, T=64, C=128, V=2204）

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

### 5.3 反向：为什么必须手写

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

### 5.4 更新：AdamW

```js
m = β1·m + (1-β1)·g            // 一阶动量（梯度的滑动平均）
v = β2·v + (1-β2)·g²           // 二阶动量（梯度平方的滑动平均）
p -= lr·m̂/(√v̂ + ε)            // 每个参数有自己的自适应步长
p -= lr·wd·p                   // 解耦的 weight decay（只对 ≥2 维的权重矩阵做）
```

`optim.js` 还会做两件训练稳定性相关的事：

- **梯度裁剪**：所有参数梯度合成一个 L2 范数，超过 `grad_clip=1.0` 就整体等比缩小（防止个别 batch 梯度爆炸）。
- **学习率调度**：前 `warmup_iters=100` 步线性升温，之后 cosine 衰减到 `min_lr`。你给的命令里 `lr_decay_iters=2000 = max_iters`，即整个训练刚好走完一次 cosine。

### 5.5 生成：自回归采样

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

### 5.6 让这几个 for 循环吃满所有 CPU 核

单线程时你的 i5-14400 只有 1 个核在跑（任务管理器里看得最清楚），3.3 s/iter。JS 本身没有多线程的 `for` 循环，
唯一的办法是 **worker_threads**（真线程，不是 async 协程）。难点不在开线程，在**怎么共享数据**：

- ❌ 普通 `Float32Array` 传给 worker 会被**复制**：一次矩阵乘就要复制几 MB，比算还慢。
- ✅ 用 `SharedArrayBuffer`（SAB）：所有线程看到同一块内存，零复制。

具体做法（[src/pool.js](src/pool.js)）：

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

## 6. 和 Python 版的差异

| 项 | nanoGPT | webGPT |
| --- | --- | --- |
| 数值精度 | float32 / bfloat16 / fp16 | 只有 float32（Float32Array） |
| 设备 | cuda / cpu / mps | 只有 CPU（所以 `--device` 被忽略） |
| 加速 | `torch.compile`、Flash Attention、MKL 多线程 | `worker_threads` 多线程矩阵乘（见 5.6）；`attention()` 仍是手写朴素实现 |
| 元数据 | `meta.pkl`（pickle） | `meta.json` |
| checkpoint | `ckpt.pt`（torch.save） | `ckpt.json`（权重 base64 + 配置 + 进度） |
| 多卡 / wandb / GradScaler | 有 | 无（单机、无日志服务） |
| `state_dict` | `lm_head.weight` 和 `wte.weight` 都出现（共享同一块内存） | 只存 `transformer.wte.weight` |
| resume 恢复 | 连优化器动量一起恢复 | 只恢复权重和进度（动量重新累积） |
| GELU | `nn.GELU()`（erf 精确版） | 同（用 A&S 7.1.26 近似 erf，误差 ~1e-7） |
| dropout | 支持 | 支持（本配置 `dropout=0`，所以等于没开） |

---

## 7. 实测结果（当时用 `output/demo/` 跑出来的，该目录已清理）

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

> 那次跑的是中文语料（词表 2204）；换成默认的 tinyshakespeare（词表 65），`step 0` 会落在 `ln(65) ≈ 4.17` 附近。

训练 200 步后 `node sample.js --out_dir=output/demo` 的输出（节选）：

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
node sample.js --out_dir=output/demo --num_samples=2 --max_new_tokens=200
```

> `output/`、`data/*`（内置样例除外）都在 `.gitignore` 里（权重每个约 5.6 MB，数据集能用 `node prepare.js`
> 或网页重新上传重建），所以新克隆的仓库里没有任何训练产物——按第 1 节跑一次就有了。

---

## 8. 读代码的顺序建议


1. `prepare.js` —— 理解「字符 ↔ 整数」和 `x / y` 是怎么切出来的（10 分钟）
2. `src/tensor.js` 的 `Tensor` + `backward()` + `linear()` —— 理解计算图和链式法则（核心）
3. `src/kernels.js` —— 那三个矩阵乘的纯循环；`linear()` 调的就是它（代码很短，先看这个再看并行）
4. `src/model.js` 的 `forward()` 和 `_block()` —— 对着上面的形状表看数据怎么流动
5. `src/tensor.js` 的 `attention()` —— 一半代码是前向，一半是反向，注释里写了每个循环在算什么
6. `src/pool.js` + `src/worker.js` —— 多线程怎么把 kernel 拆到多个核上（可选，不影响理解 GPT 本身）
7. `train.js` 的主循环 —— 就是「取 batch → 前向 → 反向 → 更新」重复 2000 次
8. `sample.js` —— 自回归采样

看完之后再回头看 `model.py`，你会发现 PyTorch 版能那么短，是因为 `loss.backward()` 帮你做掉了本项目 `tensor.js` 里那 600 行的事。

---

## 9. 常见问题

**Q：`data/`、`output/` 要不要提交 git？**

不要。`.gitignore` 已忽略 `data/*`（只放行内置的 `data/shakespeare_char`）和 `/output/`：

- `*.bin` 几 MB，`node prepare.js` 一条命令就能重建
- `ckpt.json` 每个 5～6 MB，是训练产物
- 上传的 `source.pdf` 和抽出的 `input.txt` 是本机语料，体积大还有版权问题

如果某个数据集文件之前已经被跟踪，用 `git rm --cached -r data/xxx` 取消跟踪（本地文件不受影响）。

**Q：上传 `.txt` 提示「内容本身就是乱码」？**

这份 txt 在生成时编码就丢了（比如 PDF 用自定义字体码位、被按 latin1 存成了 txt），不是本项目转坏的，
任何解码器都救不回来（utf-8 / gbk / big5 / gb18030 试过都是满屏替换符）。直接传原始 `.pdf` / `.docx`。

**Q：训练能中途停、下次接着练吗？**

能。点 Stop（或 Ctrl+C）后 `ckpt.json` 里记着 `iter_num` 和权重；下次对同一个输出目录再 Train 就是续训（`init_from=resume`）。
注意只有 val loss 变好时才会落盘，想强制每次都存：`--always_save_checkpoint=True`。

**Q：`--device=cuda` / `--compile=True` 为什么没效果？**

纯 JS 只有 CPU 实现，这两个参数只是为了「命令能原样照抄」而被接受、然后忽略（见第 6 节）。

**Q：输出目录叫什么名字？**

就是数据集目录名：`output/shakespeare_char`、`output/人性的弱点__ba7450a012` —— 和 `data/` 下的一一对应，
不再加 `out-` 前缀。CLI 和网页两条路用的是同一个名字，跟着网页里填充的值就不会找错。

所有训练/采样产物都统一在 `output/` 下（和 `data/` 同级）；命令行里写裸名字 `--out_dir=foo` 也会自动落进 `output/foo`，
只有绝对路径会原样放行。

**Q：为什么生成的中文「像中文但胡说」？**

字符级模型的记忆只有 `block_size` 个字符（本配置 64 / 256），它学的是局部统计规律，不学「意思」。
想更像样：把 `max_iters` 跑到 2000～5000、适当调大 `n_embd` / `n_layer`，或者换字符级之外的方案（本项目只做字符级）。

---

## 致谢

- [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) —— 模型、训练流程、配置系统的原始实现（MIT License）
- [karpathy/char-rnn](https://github.com/karpathy/char-rnn) —— `tinyshakespeare` 语料
- [pdfjs-dist](https://github.com/mozilla/pdf.js) —— 唯一的第三方依赖，仅用于网页上传 PDF 时抽文本
