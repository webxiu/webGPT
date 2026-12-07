/**
 * dataLoader.js —— 「poor man's data loader」，对应 train.py 里的 get_batch()
 *
 * 数据集是「一大串 token id」，训练时随机切一段连续窗口：
 *   x = data[i   : i+block]
 *   y = data[i+1 : i+block+1]   ← 每个位置的下一个字符，这就是语言模型的监督信号
 */

import fs from 'node:fs';

/**
 * 读取 prepare.py 生成的 .bin 文件（uint16 小端，和 numpy 的 tofile 完全一致）
 * @returns {Uint16Array}
 */
export function loadBin(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.length % 2 !== 0) throw new Error(`${filePath} 长度不是 2 的倍数，不是 uint16 文件`);
  // Buffer 的 byteOffset 不一定是 2 的倍数，需要时复制一份保证对齐
  if (buf.byteOffset % 2 === 0) {
    return new Uint16Array(buf.buffer, buf.byteOffset, buf.length / 2);
  }
  const copy = new Uint16Array(buf.length / 2);
  for (let i = 0; i < copy.length; i++) copy[i] = buf.readUInt16LE(i * 2);
  return copy;
}

/**
 * 随机取样一个 batch —— 对应 train.py 的 get_batch(split)
 * @param {Uint16Array} data
 * @param {number} batchSize
 * @param {number} blockSize
 * @param {{randint: (n:number)=>number}} rng
 * @returns {{x: Int32Array, y: Int32Array}} 长度都是 batchSize * blockSize
 */
export function getBatch(data, batchSize, blockSize, rng) {
  const x = new Int32Array(batchSize * blockSize);
  const y = new Int32Array(batchSize * blockSize);
  const high = data.length - blockSize; // torch.randint(len(data) - block_size, ...) 的上界（不含）
  if (high <= 0) throw new Error('数据集太短，无法切出 block_size 长度的窗口');
  for (let b = 0; b < batchSize; b++) {
    const i = rng.randint(high);
    for (let t = 0; t < blockSize; t++) {
      x[b * blockSize + t] = data[i + t];
      y[b * blockSize + t] = data[i + 1 + t];
    }
  }
  return { x, y };
}
