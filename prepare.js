/**
 * prepare.js —— 对应 data/shakespeare_char/prepare.py
 *
 * 做的事：把一个纯文本文件变成「token id 数组 + 词表」。
 *   input.txt --(统计所有出现过的字符, 建立 字符<->id 映射)--> train.bin / val.bin / meta.json
 *
 * 字符级建模是最朴素的分词方式：
 *   "hello" -> [46, 43, 50, 50, 53]   （每个字符一个 id，词表只有 65 个字符）
 * 所以模型本质上是在学「根据前面 N 个字符，预测下一个字符」。
 */

import { fileURLToPath } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const dataset = process.argv.slice(2).find((a) => !a.startsWith('--')) || 'shakespeare_char';
const dataDir = path.join(ROOT, 'data', dataset);
fs.mkdirSync(dataDir, { recursive: true });

const inputPath = path.join(dataDir, 'input.txt');
const URL_SHAKESPEARE =
  'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt';

/* ---------------- 1. 准备原始文本 ---------------- */
if (!fs.existsSync(inputPath)) {
  // 本地已经有 nanoGPT 的训练数据就直接复用，避免联网
  const sibling = path.join(ROOT, '..', 'nanoGPT', 'data', dataset, 'input.txt');
  if (fs.existsSync(sibling)) {
    fs.copyFileSync(sibling, inputPath);
    console.log(`copied input.txt from ${path.relative(ROOT, sibling)}`);
  } else {
    console.log(`downloading ${URL_SHAKESPEARE} ...`);
    const res = await fetch(URL_SHAKESPEARE);
    if (!res.ok) throw new Error(`下载失败: ${res.status}`);
    fs.writeFileSync(inputPath, await res.text());
  }
}

// Python 的 open() 默认把 \r\n 统一成 \n，这里保持一致（否则词表里会多一个 \r）
const data = fs
  .readFileSync(inputPath, 'utf8')
  .replace(/\r\n/g, '\n')
  .replace(/\r/g, '\n');

// 按「码点」切分：中文也是一个字一个 token（Python 的 str 也是按码点）
const codepoints = Array.from(data);
console.log(`length of dataset in characters: ${codepoints.length.toLocaleString()}`);

/* ---------------- 2. 建立词表 ---------------- */
const unique = Array.from(new Set(codepoints));
// 和 Python 的 sorted(list(set(data))) 一样，按码点升序
unique.sort((a, b) => a.codePointAt(0) - b.codePointAt(0));
const vocabSize = unique.length;
console.log('all the unique characters:', unique.join(''));
console.log(`vocab size: ${vocabSize.toLocaleString()}`);

const stoi = new Map();
const itos = [];
unique.forEach((ch, i) => {
  stoi.set(ch, i);
  itos.push(ch);
});
const encode = (s) => Array.from(s).map((c) => stoi.get(c));
const decode = (ids) => ids.map((i) => itos[i]).join('');

/* ---------------- 3. 划分 train / val（90% / 10%） ---------------- */
const n = codepoints.length;
const trainText = codepoints.slice(0, Math.floor(n * 0.9)).join('');
const valText = codepoints.slice(Math.floor(n * 0.9)).join('');

const trainIds = encode(trainText);
const valIds = encode(valText);
console.log(`train has ${trainIds.length.toLocaleString()} tokens`);
console.log(`val has ${valIds.length.toLocaleString()} tokens`);

/* ---------------- 4. 存成二进制（uint16，和 numpy 的 tofile 一致） ---------------- */
function writeBin(file, ids) {
  const buf = Buffer.alloc(ids.length * 2);
  for (let i = 0; i < ids.length; i++) buf.writeUInt16LE(ids[i], i * 2);
  fs.writeFileSync(file, buf);
}
writeBin(path.join(dataDir, 'train.bin'), trainIds);
writeBin(path.join(dataDir, 'val.bin'), valIds);

/* ---------------- 5. 存词表（Python 用 pickle，JS 用 JSON） ---------------- */
fs.writeFileSync(
  path.join(dataDir, 'meta.json'),
  JSON.stringify({
    vocab_size: vocabSize,
    itos,
    stoi: Object.fromEntries(stoi),
    // 方便纯文本阅读时确认
    note: `char-level tokenizer, ${vocabSize} tokens`,
  }),
);

console.log(`\nwrote ${path.relative(ROOT, dataDir)}/{train.bin, val.bin, meta.json}`);
// 自检：随机解码一段，确认能还原
const demo = valIds.slice(0, 80);
console.log('sample decode:', JSON.stringify(decode(demo)));
