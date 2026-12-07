/**
 * worker.js —— 跑在 worker 线程里的「工人」
 *
 * 它自己不复制任何数据：主线程把输入写进 SharedArrayBuffer，
 * 所有线程看到的是同一块内存；工人只负责算自己抢到的那几行。
 *
 * 通信协议（postMessage 只传几个整数 + 共享内存引用，很便宜）：
 *   {type:'bind',  x, w, b, out, ctrl}   绑定共享缓冲（一次性）
 *   {type:'task',  op, N, Cin, Cout, hasBias, numChunks, chunkRows}
 *   {type:'exit'}                        下班
 */
import { parentPort } from 'node:worker_threads';
import { runLinearChunks } from './kernels.js';

let bufs = null;
let ctrl = null;

parentPort.on('message', (msg) => {
  if (msg.type === 'bind') {
    bufs = {
      x: new Float32Array(msg.x),
      w: new Float32Array(msg.w),
      b: new Float32Array(msg.b),
      out: new Float32Array(msg.out),
    };
    ctrl = new Int32Array(msg.ctrl);
    return;
  }

  if (msg.type === 'exit') {
    parentPort.close();
    return;
  }

  if (msg.type === 'task') {
    const { op, N, Cin, Cout, hasBias, numChunks, chunkRows } = msg;
    // 抢活干
    runLinearChunks(op, bufs, N, Cin, Cout, hasBias, numChunks, chunkRows, ctrl);
    // 报到：Atomics.add 返回的是加之前的值，没关系，主线程只比较总数
    Atomics.add(ctrl, 1, 1);
    Atomics.notify(ctrl, 1);
  }
});
