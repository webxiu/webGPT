/**
 * pool.js —— 多线程矩阵乘的调度器
 *
 * 为什么需要它：Node 的 JS 只在一个线程里跑，`for` 循环再快也只能用 1 个核。
 * 想让多核都用起来，唯一办法是 worker_threads（真线程，不是 async 协程）。
 *
 * 难点是「线程之间怎么共享数据」：普通 Float32Array 传给 worker 会被**复制**，
 * 每算一次矩阵都复制几 MB，得不偿失。所以这里用 SharedArrayBuffer（SAB）：
 * 所有线程直接看到同一块内存，不用复制。
 *
 * 一次矩阵乘的流程：
 *   1. 主线程把 x / W 拷进共享缓冲（一次 memcpy，几百 KB，微秒级）
 *   2. 把「任务描述」postMessage 给每个 worker（只有 6 个整数）
 *   3. 主线程自己也干活，谁先干完谁用 Atomics.add 抢下一块（工作窃取）
 *   4. 主线程用 Atomics.wait 睡觉，直到所有线程报到
 *   5. 把共享缓冲里的结果拷回普通数组
 *
 * 注意：因为按输出行切分，每个元素的计算顺序和单线程完全一样，
 * 所以并行结果和单线程结果是**逐位相同**的（不会因为并行产生浮点差异）。
 */

import { Worker } from 'node:worker_threads';
import os from 'node:os';
import { runLinearChunks } from './kernels.js';

const WORKER_URL = new URL('./worker.js', import.meta.url);

const DEFAULT_MIN_MACS = 2_000_000; // 计算量小于这个就不值得并行（调度开销占太大比例）
const TASK_TIMEOUT_MS = 120_000; // 防止 worker 崩了之后主线程无限等

export class MatmulPool {
  /**
   * @param {{rows:number, vocab:number, nEmbd:number, numWorkers?:number|null, minMacs?:number}} opts
   *   rows      : 一次前向的 token 行数（= batch_size * block_size）
   *   vocab     : 词表大小（决定最大矩阵的宽度）
   *   nEmbd     : 隐藏维度（决定中间层宽度 4C）
   *   numWorkers: 线程数，null = 自动（核数-1，最多 8）；0 = 关闭并行
   */
  constructor({ rows, vocab, nEmbd, numWorkers = null, minMacs = DEFAULT_MIN_MACS }) {
    const C = nEmbd;
    const V = vocab;
    const N = rows;

    // 三个共享缓冲要能容纳「最大」的那次矩阵乘
    this.xLen = N * Math.max(V, 4 * C, C); // 输入 x（或 dy），最大是 lm_head 的 [N, V]
    this.wLen = Math.max(V * C, 4 * C * C, 3 * C * C, N * 4 * C, N * C); // 权重 W（或反向对 dW 时的 x）
    this.bLen = Math.max(V, 4 * C);
    this.outLen = Math.max(N * V, N * 4 * C, N * C, V * C, 4 * C * C);
    this.minMacs = minMacs;

    this.xSAB = new SharedArrayBuffer(this.xLen * 4);
    this.wSAB = new SharedArrayBuffer(this.wLen * 4);
    this.bSAB = new SharedArrayBuffer(this.bLen * 4);
    this.outSAB = new SharedArrayBuffer(this.outLen * 4);
    this.ctrlSAB = new SharedArrayBuffer(16); // Int32Array(4)：[0]=抢到哪了 [1]=完成线程数

    this.bufs = {
      x: new Float32Array(this.xSAB),
      w: new Float32Array(this.wSAB),
      b: new Float32Array(this.bSAB),
      out: new Float32Array(this.outSAB),
    };
    this.ctrl = new Int32Array(this.ctrlSAB);

    const auto = Math.min(8, Math.max(1, (os.availableParallelism?.() ?? os.cpus().length) - 1));
    const n = numWorkers === null || numWorkers === undefined ? auto : numWorkers;

    this.workers = [];
    for (let i = 0; i < n; i++) {
      const w = new Worker(WORKER_URL);
      w.unref(); // 主线程结束时不要被 worker 拖住
      w.postMessage({
        type: 'bind',
        x: this.xSAB,
        w: this.wSAB,
        b: this.bSAB,
        out: this.outSAB,
        ctrl: this.ctrlSAB,
      });
      this.workers.push(w);
    }
    this.numWorkers = this.workers.length;

    const mb = ((this.xLen + this.wLen + this.bLen + this.outLen) * 4) / 1024 / 1024;
    console.log(
      this.numWorkers > 0
        ? `parallel matmul: ${this.numWorkers} 个 worker 线程 + 主线程, 共享内存 ${mb.toFixed(1)} MB`
        : 'parallel matmul: 关闭（单线程）',
    );
  }

  /* ---------------- 容量判断 ---------------- */

  canForward(N, Cin, Cout) {
    return (
      this.numWorkers > 0 &&
      N * Cin * Cout >= this.minMacs &&
      N * Cin <= this.xLen &&
      Cout * Cin <= this.wLen &&
      Cout <= this.bLen &&
      N * Cout <= this.outLen
    );
  }

  canBackward(N, Cin, Cout) {
    return (
      this.numWorkers > 0 &&
      N * Cin * Cout >= this.minMacs &&
      N * Cout <= this.xLen && // dy
      Cout * Cin <= this.wLen && // W
      N * Cin <= this.wLen && // 反向对 dW 时的 x
      Math.max(N * Cin, Cout * Cin) <= this.outLen
    );
  }

  /* ---------------- 任务分发 ---------------- */

  _dispatch(op, N, Cin, Cout, hasBias) {
    const ctrl = this.ctrl;
    Atomics.store(ctrl, 0, 0);
    Atomics.store(ctrl, 1, 0);

    const outRows = op === 'dw' ? Cout : N; // 按输出行切分
    const numChunks = Math.max(1, Math.min(outRows, this.numWorkers * 4));
    const chunkRows = Math.ceil(outRows / numChunks);
    const msg = { type: 'task', op, N, Cin, Cout, hasBias, numChunks, chunkRows };

    for (let i = 0; i < this.workers.length; i++) this.workers[i].postMessage(msg);

    // 主线程也参与干活（不然它就只是干等，白浪费一个核）
    runLinearChunks(op, this.bufs, N, Cin, Cout, hasBias, numChunks, chunkRows, ctrl);
    Atomics.add(ctrl, 1, 1); // 主线程自己也要报到

    const total = this.workers.length + 1;
    const deadline = Date.now() + TASK_TIMEOUT_MS;
    for (;;) {
      const done = Atomics.load(ctrl, 1);
      if (done >= total) break;
      if (Date.now() > deadline) {
        throw new Error(`并行矩阵乘超时：${done}/${total} 个线程报到（worker 可能崩了）`);
      }
      Atomics.wait(ctrl, 1, done, 1000); // 睡觉，等 worker 叫醒
    }
  }

  /* ---------------- 三个算子（普通数组 <-> 共享缓冲来回复制） ---------------- */

  linearForward(xd, N, Cin, Cout, wd, bd, out) {
    this.bufs.x.set(xd); // x  [N, Cin]
    this.bufs.w.set(wd); // W  [Cout, Cin]
    if (bd) this.bufs.b.set(bd);
    this._dispatch('fwd', N, Cin, Cout, !!bd);
    out.set(this.bufs.out.subarray(0, N * Cout));
  }

  linearBackwardDX(dyd, N, Cin, Cout, wd, dx) {
    this.bufs.x.set(dyd); // dy [N, Cout]
    this.bufs.w.set(wd); // W  [Cout, Cin]
    this._dispatch('dx', N, Cin, Cout, false);
    dx.set(this.bufs.out.subarray(0, N * Cin));
  }

  linearBackwardDW(dyd, N, Cin, Cout, xd, dw) {
    this.bufs.x.set(dyd); // dy [N, Cout]
    this.bufs.w.set(xd); // x  [N, Cin]
    this._dispatch('dw', N, Cin, Cout, false);
    dw.set(this.bufs.out.subarray(0, Cout * Cin));
  }

  shutdown() {
    for (const w of this.workers) {
      try {
        w.postMessage({ type: 'exit' });
      } catch {
        /* 已经退出就算了 */
      }
      w.terminate();
    }
    this.workers = [];
    this.numWorkers = 0;
  }
}

/* ---------------- 全局单例（tensor.js 用它） ---------------- */

let pool = null;

export function initPool(opts) {
  shutdownPool();
  pool = new MatmulPool(opts);
  return pool;
}

export function getPool() {
  return pool;
}

export function shutdownPool() {
  if (pool) {
    pool.shutdown();
    pool = null;
  }
}
