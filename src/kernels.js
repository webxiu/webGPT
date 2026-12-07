/**
 * kernels.js —— 纯计算 kernel（不含 autograd 逻辑）
 *
 * 单独抽出来的原因：主线程和 worker 线程要跑**完全同一份**代码，
 * 否则并行版的数值和单线程版会有差异，梯度校验就没意义了。
 *
 * 三个函数都按「输出行」切分：rowStart / rowEnd 是输出矩阵的行区间。
 *   linearForward     out[n,:] = x[n,:] @ Wᵀ + b        （输出行 = batch 行）
 *   linearBackwardDX  dx[n,:]  = dy[n,:] @ W            （输出行 = batch 行）
 *   linearBackwardDW  dW[o,:]  = Σ_n dy[n,o] · x[n,:]   （输出行 = 输出通道）
 * 因为按行切，任意切法都不影响结果 —— 每个元素的计算顺序和单线程完全一样，
 * 所以并行版和单线程版是**逐位相同**的。
 */

/**
 * 前向：y = x @ Wᵀ + b
 * @param {Float32Array} xd [N, Cin]
 * @param {Float32Array} wd [Cout, Cin]
 * @param {Float32Array|null} bd [Cout]
 * @param {Float32Array} out [N, Cout]
 */
export function linearForward(xd, N, Cin, wd, Cout, bd, out, rowStart, rowEnd) {
  // 内层用 4 个累加器手工展开：CPU 的浮点加法有 4 拍左右延迟，
  // 只用一个累加器时下一次加法要等上一次算完，展开后 4 条链并行。
  for (let n = rowStart; n < rowEnd; n++) {
    const xo = n * Cin;
    const oo = n * Cout;
    for (let o = 0; o < Cout; o++) {
      const wo = o * Cin;
      let s0 = 0;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;
      let i = 0;
      const lim = Cin - (Cin & 3);
      for (; i < lim; i += 4) {
        s0 += xd[xo + i] * wd[wo + i];
        s1 += xd[xo + i + 1] * wd[wo + i + 1];
        s2 += xd[xo + i + 2] * wd[wo + i + 2];
        s3 += xd[xo + i + 3] * wd[wo + i + 3];
      }
      let s = s0 + s1 + s2 + s3;
      for (; i < Cin; i++) s += xd[xo + i] * wd[wo + i];
      out[oo + o] = bd ? s + bd[o] : s;
    }
  }
}

/**
 * 反向对输入求导：dx = dy @ W
 * @param {Float32Array} dyd [N, Cout]
 * @param {Float32Array} wd  [Cout, Cin]
 * @param {Float32Array} dx  [N, Cin]   （会被先清零）
 */
export function linearBackwardDX(dyd, N, Cout, wd, Cin, dx, rowStart, rowEnd) {
  dx.fill(0, rowStart * Cin, rowEnd * Cin);
  for (let n = rowStart; n < rowEnd; n++) {
    const dyO = n * Cout;
    const dxO = n * Cin;
    for (let o = 0; o < Cout; o++) {
      const g = dyd[dyO + o];
      if (g === 0) continue;
      const wo = o * Cin;
      for (let i = 0; i < Cin; i++) dx[dxO + i] += g * wd[wo + i];
    }
  }
}

/**
 * 反向对权重求导：dW = dyᵀ @ x
 * @param {Float32Array} dyd [N, Cout]
 * @param {Float32Array} xd  [N, Cin]
 * @param {Float32Array} dw  [Cout, Cin] （会被先清零，行区间 = 输出通道区间）
 */
export function linearBackwardDW(dyd, N, Cout, xd, Cin, dw, rowStart, rowEnd) {
  dw.fill(0, rowStart * Cin, rowEnd * Cin);
  for (let o = rowStart; o < rowEnd; o++) {
    const wo = o * Cin;
    for (let n = 0; n < N; n++) {
      const g = dyd[n * Cout + o];
      if (g === 0) continue;
      const xo = n * Cin;
      for (let i = 0; i < Cin; i++) dw[wo + i] += g * xd[xo + i];
    }
  }
}

/**
 * 「工作窃取」式的任务循环：主线程和每个 worker 都调用它，
 * 谁先干完谁就来抢下一个 chunk（Atomics.add 是原子自增，保证不重复）。
 *
 * 这样就不怕 CPU 大小核混搭（P 核快、E 核慢）造成的负载不均。
 *
 * @param {Int32Array} ctrl 共享控制块：[0] = 下一个 chunk 编号, [1] = 已完成线程数
 */
export function runLinearChunks(op, bufs, N, Cin, Cout, hasBias, numChunks, chunkRows, ctrl) {
  const outRows = op === 'dw' ? Cout : N;
  for (;;) {
    const c = Atomics.add(ctrl, 0, 1);
    if (c >= numChunks) break;
    const start = c * chunkRows;
    const end = Math.min(outRows, start + chunkRows);
    if (start >= end) continue;

    if (op === 'fwd') {
      linearForward(bufs.x, N, Cin, bufs.w, Cout, hasBias ? bufs.b : null, bufs.out, start, end);
    } else if (op === 'dx') {
      linearBackwardDX(bufs.x, N, Cout, bufs.w, Cin, bufs.out, start, end);
    } else {
      linearBackwardDW(bufs.x, N, Cout, bufs.w, Cin, bufs.out, start, end);
    }
  }
}
