/**
 * tokenizer.js —— 字符级分词器的编码/解码（对应 prepare.py 里的 encode/decode）
 *
 * Python 那边用 pickle 存 meta.pkl；JS 这边直接存 JSON（便于人眼看懂）。
 */

import fs from 'node:fs';

export class CharTokenizer {
  /**
   * @param {string[]} itos 下标 -> 字符
   */
  constructor(itos) {
    this.itos = itos;
    this.stoi = new Map();
    for (let i = 0; i < itos.length; i++) this.stoi.set(itos[i], i);
  }

  get vocabSize() {
    return this.itos.length;
  }

  /** 字符串 -> token id 数组 */
  encode(s) {
    const out = [];
    for (const ch of s) {
      const id = this.stoi.get(ch);
      // 训练语料里没有出现过的字符：跳过（Python 版会直接 KeyError）
      if (id !== undefined) out.push(id);
    }
    return out;
  }

  /** token id 数组 -> 字符串 */
  decode(ids) {
    let s = '';
    for (const id of ids) s += this.itos[id] ?? '';
    return s;
  }
}

/** 从 data/<dataset>/meta.json 读取分词器 */
export function loadMeta(metaPath) {
  const raw = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
  const tok = new CharTokenizer(raw.itos);
  return { vocabSize: raw.vocab_size, itos: raw.itos, stoi: raw.stoi, tokenizer: tok };
}
