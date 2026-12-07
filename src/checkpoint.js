/**
 * checkpoint.js —— 保存 / 读取模型权重
 *
 * Python 用 torch.save 存 pickle；JS 这边用 JSON + base64（把 Float32Array 的原始字节编码成字符串）。
 * 一个 ckpt.json 里同时存了：权重、模型结构参数、训练进度、训练配置。
 */

import fs from 'node:fs';

function encodeTensor(data) {
  return Buffer.from(data.buffer, data.byteOffset, data.byteLength).toString('base64');
}

function decodeTensor(b64) {
  const buf = Buffer.from(b64, 'base64');
  const out = new Float32Array(buf.length / 4);
  new Uint8Array(out.buffer).set(buf); // 小端序（x86 / ARM 都是小端）
  return out;
}

/**
 * @param {string} file
 * @param {{model: import('./model.js').GPT, modelArgs: object, config: object,
 *          iterNum: number, bestValLoss: number}} payload
 */
export function saveCheckpoint(file, { model, modelArgs, config, iterNum, bestValLoss }) {
  const tensors = {};
  for (const [name, t] of Object.entries(model.stateDict())) {
    tensors[name] = { shape: t.shape, data: encodeTensor(t.data) };
  }
  const obj = { model: tensors, model_args: modelArgs, config, iter_num: iterNum, best_val_loss: bestValLoss };
  fs.writeFileSync(file, JSON.stringify(obj));
  return obj;
}

/** @returns {{modelArgs: object, config: object, iterNum: number, bestValLoss: number, stateDict: Record<string, Float32Array>}} */
export function loadCheckpoint(file) {
  const obj = JSON.parse(fs.readFileSync(file, 'utf8'));
  const stateDict = {};
  for (const [name, v] of Object.entries(obj.model)) stateDict[name] = decodeTensor(v.data);
  return {
    modelArgs: obj.model_args,
    config: obj.config,
    iterNum: obj.iter_num,
    bestValLoss: obj.best_val_loss,
    stateDict,
  };
}
