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

import { extractTextFromFile, isGarbledText } from './src/extract.js';

import { fileURLToPath } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const dataset = process.argv.slice(2).find((a) => !a.startsWith('--')) || 'shakespeare_char';
// --input=../book.docx：直接吃任意文档（.txt/.md/.docx/.doc/.pdf），先转成 input.txt
const inputArg = process.argv
  .slice(2)
  .find((a) => a.startsWith('--input='))
  ?.slice('--input='.length);
// --url=https://.../xxx.txt：换一个下载地址（默认是作者的 tiny shakespeare）
const urlArg = process.argv
  .slice(2)
  .find((a) => a.startsWith('--url='))
  ?.slice('--url='.length);
const dataDir = path.join(ROOT, 'data', dataset);
fs.mkdirSync(dataDir, { recursive: true });

const inputPath = path.join(dataDir, 'input.txt');
const URL_SHAKESPEARE =
  'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt';

/* ---------------- 1. 准备原始文本 ---------------- */
if (inputArg) {
  // 文档 -> 纯文本（docx 解 zip、pdf 抽内容流，详见 src/extract.js）
  const { text, format, chars, warnings } = await extractTextFromFile(inputArg);
  warnings.forEach((w) => console.log(`  ! ${w}`));
  const clean = text.replace(/\r\n?/g, '\n');
  if (!clean.trim()) throw new Error(`${inputArg} 里没有抽取到文本，无法训练`);
  if (isGarbledText(clean)) {
    throw new Error(
      `${inputArg} 抽出来的文本是乱码（编码在转换时丢失），训出来只会是乱码；请直接给 .pdf / .docx 原件，或换成 UTF-8 编码的 .txt`,
    );
  }
  fs.writeFileSync(inputPath, clean);
  // 原文件也留一份，方便回溯是哪份文档生成的
  fs.copyFileSync(path.resolve(inputArg), path.join(dataDir, `source${path.extname(inputArg).toLowerCase() || '.txt'}`));
  console.log(`extracted ${chars.toLocaleString()} chars from ${inputArg} (${format})`);
} else if (!fs.existsSync(inputPath)) {
  // data/<dataset>/ 的语料只由本项目自己产生：缺 input.txt 就下载，
  // 或者用 --input / --url 显式指定来源。不读取任何其它项目的文件。
  const url = urlArg || URL_SHAKESPEARE;
  console.log(`downloading ${url} ...`);
  let text;
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(60000) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    text = await res.text();
  } catch (e) {
    throw new Error(
      `下载失败：${e.message}\n` +
        `  · 网络访问不了 GitHub：node prepare.js --input=<本机某个 .txt / .md / .pdf / .docx>\n` +
        `  · 或者换一个可用地址：node prepare.js --url=<某个 .txt 的下载地址>`,
    );
  }
  fs.writeFileSync(inputPath, text);
  console.log(`downloaded ${(text.length / 1024).toFixed(0)} KB -> ${path.relative(ROOT, inputPath)}`);
}

// Python 的 open() 默认把 \r\n 统一成 \n，这里保持一致（否则词表里会多一个 \r）
const data = fs
  .readFileSync(inputPath, 'utf8')
  .replace(/\r\n/g, '\n')
  .replace(/\r/g, '\n');

// input.txt 本身是乱码时提醒一句（.bin 会照常生成，但词表只有几百个拉丁字符）
if (isGarbledText(data.slice(0, 40000))) {
  console.log('\n  ! 警告：input.txt 看起来是乱码（编码在转换时丢失），训出来的文本也会是乱码');
  console.log('  !      建议直接上传 .pdf / .docx 原件，或换成 UTF-8 编码的 .txt\n');
}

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
