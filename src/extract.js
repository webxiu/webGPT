/**
 * extract.js —— 把各种文档统一成纯文本
 *
 * prepare.js 原本只认 data/<dataset>/input.txt，这里补上一层「任意文档 -> 纯文本」，
 * 于是命令行和网页端都能直接丢 .docx / .pdf 进去：
 *
 *   .txt .md .markdown .csv .json   按 UTF-8 读；自动识别 UTF-16 BOM，乱码时回退 GBK
 *   .docx                          解 zip -> word/document.xml -> 去标签（只用标准库 zlib）
 *   .pdf                           装了 pdfjs-dist 就用它；没装则用内置的极简解析（会给出警告）
 *   .doc                           旧版 OLE 二进制，尽力而为抽取（会给出警告）
 *
 * 不引入强依赖：整份实现只用 node 标准库。
 */

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

export const SUPPORTED_EXTENSIONS = [
  '.txt',
  '.md',
  '.markdown',
  '.text',
  '.csv',
  '.json',
  '.docx',
  '.doc',
  '.pdf',
];

/** 给页面/终端展示用的说明 */
export const SUPPORTED_LABEL = '.txt / .md / .docx / .doc / .pdf';

export function isSupportedDocument(fileName) {
  return SUPPORTED_EXTENSIONS.includes(path.extname(String(fileName || '')).toLowerCase());
}

/** 从磁盘上的文件抽取文本 */
export async function extractTextFromFile(filePath) {
  const abs = path.resolve(process.cwd(), filePath);
  if (!fs.existsSync(abs)) throw new Error(`文件不存在: ${abs}`);
  return extractTextFromBuffer(fs.readFileSync(abs), path.basename(abs));
}

/**
 * 从内存里的字节抽取文本
 * @param {Buffer|Uint8Array} input
 * @param {string} fileName 用来判断格式（只看扩展名）
 * @returns {Promise<{text:string, format:string, chars:number, unique:number, warnings:string[]}>}
 */
export async function extractTextFromBuffer(input, fileName) {
  const buf = Buffer.isBuffer(input) ? input : Buffer.from(input);
  const ext = path.extname(String(fileName || '')).toLowerCase();

  let result;
  switch (ext) {
    case '.docx':
      result = extractDocx(buf);
      break;
    case '.doc':
      result = extractDoc(buf);
      break;
    case '.pdf':
      result = await extractPdf(buf);
      break;
    default:
      // .txt / .md / 未知扩展名：都按纯文本处理
      result = { text: decodeSmartText(buf), warnings: [] };
      break;
  }

  const text = normalizeText(repairMojibake(result.text || ''));
  const warnings = result.warnings || [];
  if (!text.trim()) warnings.push('没有抽取到任何文本内容');

  const garbled = isGarbledText(text);
  if (garbled && !warnings.some((w) => w.includes('乱码'))) {
    warnings.push('这段文本本身就是乱码（编码在转换时丢失了）：请直接上传 .pdf / .docx 原件，或换成 UTF-8 编码的 .txt');
  }

  return {
    text,
    garbled,
    format: ext ? ext.slice(1) : 'text',
    chars: Array.from(text).length,
    unique: countUnique(text),
    warnings,
  };
}

/* -------------------------------------------------------------------------- */
/* 通用                                                                        */
/* -------------------------------------------------------------------------- */

/** 统一的文本清洗：换行规范化、去掉 PDF 解析残留的控制字符、压缩空行 */
function normalizeText(s) {
  return s
    .replace(/\r\n?/g, '\n')
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, '')
    .replace(/\uFEFF/g, '')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function countUnique(text) {
  let n = 0;
  const seen = new Set();
  for (const ch of text) {
    if (!seen.has(ch)) {
      seen.add(ch);
      n++;
    }
  }
  return n;
}

/** 统计可疑字符：C1 控制符 / 西欧重音字符 / 汉字 */
function analyzeText(text) {
  const chars = Array.from(text.slice(0, 40000));
  let cjk = 0;
  let latinHigh = 0;
  let c1 = 0;
  for (const ch of chars) {
    const c = ch.codePointAt(0);
    if (c >= 0x4e00 && c <= 0x9fff) cjk++;
    else if (c >= 0x80 && c <= 0x9f) c1++;
    else if (c >= 0xa0 && c <= 0x24f) latinHigh++;
  }
  return { total: chars.length || 1, cjk, latinHigh, c1 };
}

/**
 * 是否是「编码丢失」型乱码：
 *  - 大量 C1 控制符（\u0080-\u009F，正常文本里不应出现）
 *  - 或满篇西欧重音字符却基本没有汉字（典型：中文 PDF/HTML 被按 latin1 转过一道）
 */
export function isGarbledText(text) {
  const { total, cjk, latinHigh, c1 } = analyzeText(text);
  if (total < 200) return false;
  if (c1 / total > 0.01) return true;
  return latinHigh / total > 0.3 && cjk / total < 0.02;
}

/** 文本是否大片乱码（PDF 用了自定义字形编码时会出现） */
function looksGarbled(text) {
  const chars = Array.from(text);
  if (chars.length < 40) return false;
  if (isGarbledText(text)) return true;

  let bad = 0;
  for (const ch of chars) {
    const c = ch.codePointAt(0);
    if (c === 9 || c === 10 || c === 13) continue;
    if (c >= 0x20 && c <= 0x7e) continue;
    if (c >= 0xa0 && c <= 0x24f) continue;
    if (c >= 0x4e00 && c <= 0x9fff) continue; // 常用汉字
    if (c >= 0x3000 && c <= 0x303f) continue; // 中文标点
    if (c >= 0xff00 && c <= 0xffef) continue; // 全角字符
    if (c >= 0x2000 && c <= 0x206f) continue; // 标点/破折号
    bad++;
  }
  return bad / chars.length > 0.15;
}

/** 汉字数量（用于判断修复是否真的变好） */
function countCjk(text) {
  let n = 0;
  for (const ch of text) {
    const c = ch.codePointAt(0);
    if ((c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3000 && c <= 0x303f) || (c >= 0xff00 && c <= 0xffef)) n++;
  }
  return n;
}

/**
 * 修复「双重编码」乱码：UTF-8 字节被当成 Latin-1 读过一遍，再存成 UTF-8 就变成
 * “å‡†å¤‡” "Ã¿Ã°" 这种。做法是把可见字符塞回 latin1 再按 utf8 解一次，
 * 只有当「变好」（汉字明显变多、且没有出现替换符）时才采纳。
 */
function repairMojibake(text) {
  if (!text || text.length < 8) return text;

  const sample = text.slice(0, 20000);
  let latin1Chars = 0;
  let c1Controls = 0;
  for (const ch of sample) {
    const c = ch.codePointAt(0);
    if (c >= 0x80 && c <= 0x9f) c1Controls++;
    else if (c >= 0xa0 && c <= 0xff) latin1Chars++;
  }
  const ratio = (latin1Chars + c1Controls) / (sample.length || 1);
  if (ratio < 0.2 && c1Controls === 0) return text;
  // 有超过 U+00FF 的字符就塞不回 latin1，直接放弃
  for (const ch of text) {
    if (ch.codePointAt(0) > 0xff) return text;
  }

  let fixed;
  try {
    fixed = Buffer.from(text, 'latin1').toString('utf8');
  } catch {
    return text;
  }
  if (!fixed || fixed.includes('\uFFFD')) return text;

  const before = countCjk(sample);
  const after = countCjk(fixed.slice(0, 20000));
  if (after > before * 1.5 + 4) return fixed;
  return text;
}

/** 纯文本解码：BOM -> UTF-16，UTF-8 出现替换符时回退 GBK */
function decodeSmartText(buf) {
  if (buf.length >= 3 && buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf) {
    return buf.toString('utf8', 3);
  }
  if (buf.length >= 2 && buf[0] === 0xff && buf[1] === 0xfe) {
    return buf.toString('utf16le', 2);
  }
  if (buf.length >= 2 && buf[0] === 0xfe && buf[1] === 0xff) {
    // UTF-16BE：交换字节后按 LE 读
    const copy = Buffer.from(buf.subarray(0, buf.length - ((buf.length - 2) % 2)));
    copy.swap16();
    return copy.toString('utf16le', 0);
  }

  const utf8 = buf.toString('utf8');
  if (!utf8.includes('\uFFFD')) return utf8;
  try {
    // Node 自带 full-icu，可以解 GBK；解不出来就保留 utf8 结果
    return new TextDecoder('gbk').decode(buf);
  } catch {
    return utf8;
  }
}

/* -------------------------------------------------------------------------- */
/* .docx —— 其实就是个 zip                                                     */
/* -------------------------------------------------------------------------- */

function readZipEntries(buf) {
  const EOCD = 0x06054b50;
  let eocd = -1;
  const from = Math.max(0, buf.length - 22 - 0xffff);
  for (let i = buf.length - 22; i >= from; i--) {
    if (buf.readUInt32LE(i) === EOCD) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw new Error('不是有效的 docx/zip 文件（找不到中央目录）');

  const count = buf.readUInt16LE(eocd + 10);
  let off = buf.readUInt32LE(eocd + 16);
  const entries = new Map();
  for (let i = 0; i < count; i++) {
    if (off + 46 > buf.length || buf.readUInt32LE(off) !== 0x02014b50) break;
    const method = buf.readUInt16LE(off + 10);
    const compSize = buf.readUInt32LE(off + 20);
    const nameLen = buf.readUInt16LE(off + 28);
    const extraLen = buf.readUInt16LE(off + 30);
    const commentLen = buf.readUInt16LE(off + 32);
    const localOff = buf.readUInt32LE(off + 42);
    const name = buf.toString('utf8', off + 46, off + 46 + nameLen).replace(/\\/g, '/');
    entries.set(name, { method, compSize, localOff });
    off += 46 + nameLen + extraLen + commentLen;
  }
  return entries;
}

function readZipFile(buf, entry) {
  const lo = entry.localOff;
  if (lo + 30 > buf.length || buf.readUInt32LE(lo) !== 0x04034b50) {
    throw new Error('zip 局部文件头损坏');
  }
  const nameLen = buf.readUInt16LE(lo + 26);
  const extraLen = buf.readUInt16LE(lo + 28);
  const start = lo + 30 + nameLen + extraLen;
  const comp = buf.subarray(start, start + entry.compSize);
  if (entry.method === 0) return comp;
  if (entry.method === 8) return zlib.inflateRawSync(comp);
  throw new Error(`不支持的 zip 压缩方式: ${entry.method}`);
}

function xmlToText(xml) {
  return xml
    .replace(/<w:tab\b[^>]*\/?>/g, '\t')
    .replace(/<w:br\b[^>]*\/?>/g, '\n')
    .replace(/<w:cr\b[^>]*\/?>/g, '\n')
    .replace(/<\/w:p>/g, '\n')
    .replace(/<[^>]+>/g, '')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => safeFromCodePoint(parseInt(hex, 16)))
    .replace(/&#(\d+);/g, (_, dec) => safeFromCodePoint(parseInt(dec, 10)))
    .replace(/&amp;/g, '&');
}

function safeFromCodePoint(cp) {
  try {
    return String.fromCodePoint(cp);
  } catch {
    return '';
  }
}

function extractDocx(buf) {
  const entries = readZipEntries(buf);
  const main = entries.get('word/document.xml');
  if (!main) throw new Error('docx 里找不到 word/document.xml');

  let text = xmlToText(readZipFile(buf, main).toString('utf8'));
  // 脚注 / 尾注里也常有正文内容
  for (const name of entries.keys()) {
    if (/^word\/(footnotes|endnotes)\.xml$/.test(name)) {
      text += '\n' + xmlToText(readZipFile(buf, entries.get(name)).toString('utf8'));
    }
  }
  return { text, warnings: [] };
}

/* -------------------------------------------------------------------------- */
/* .pdf                                                                        */
/* -------------------------------------------------------------------------- */

async function extractPdf(buf) {
  const warnings = [];

  // 1) 优先用 pdfjs-dist（能正确处理中文 CID 字体 / 字体子集）
  let text = '';
  const viaPdfjs = await tryPdfjsText(buf);
  if (typeof viaPdfjs === 'string') {
    text = viaPdfjs;
  } else {
    // 2) 内置极简解析：只认未做字体子集化的 PDF
    text = pdfFallbackText(buf);
    if (text.trim()) {
      warnings.push(
        `pdfjs-dist 解析失败（${viaPdfjs.error}），已改用内置极简解析：中文 PDF 可能乱码，建议先转成 .txt/.md`,
      );
    } else {
      warnings.push(`pdfjs-dist 解析失败：${viaPdfjs.error}`);
    }
  }

  if (!text.trim()) {
    warnings.push('这个 PDF 抽不到文本（可能是扫描件/图片版）；请先转成 .txt / .md 再试');
  } else if (looksGarbled(text)) {
    warnings.push('抽出的文本乱码比例偏高（该 PDF 用了自定义字形编码）；建议转成 .txt/.md 再上传');
  }
  return { text, warnings };
}

/** @returns {Promise<string|null|{error:string}>} 成功返回文本，失败返回 {error} */
async function tryPdfjsText(buf) {
  try {
    const mod = await import('pdfjs-dist/legacy/build/pdf.mjs');
    const task = mod.getDocument({
      data: new Uint8Array(buf),
      isEvalSupported: false,
      useSystemFonts: true,
      disableFontFace: true,
    });
    const doc = await task.promise;
    const pages = [];
    for (let p = 1; p <= doc.numPages; p++) {
      const page = await doc.getPage(p);
      const content = await page.getTextContent();
      pages.push(content.items.map((it) => (it.str ?? '') + (it.hasEOL ? '\n' : '')).join(''));
      page.cleanup();
    }
    await task.destroy();
    return pages.join('\n');
  } catch (err) {
    return { error: err?.message || String(err) };
  }
}

/** 把 PDF 里所有 stream...endstream 抓出来（压缩的尝试 inflate） */
function collectPdfStreams(buf) {
  const s = buf.toString('latin1');
  const streams = [];
  let idx = 0;
  for (;;) {
    const p = s.indexOf('stream', idx);
    if (p === -1) break;
    if (s.slice(Math.max(0, p - 3), p) === 'end') {
      idx = p + 6;
      continue;
    }
    let start = p + 6;
    if (s[start] === '\r') start++;
    if (s[start] === '\n') start++;
    const end = s.indexOf('endstream', start);
    if (end === -1) break;
    let tail = end;
    while (tail > start && (s[tail - 1] === '\n' || s[tail - 1] === '\r')) tail--;
    streams.push(buf.subarray(start, tail));
    idx = end + 9;
  }
  return streams;
}

function decodePdfStream(raw) {
  if (!raw.length) return null;
  for (const fn of [zlib.inflateSync, zlib.inflateRawSync]) {
    try {
      return fn(raw);
    } catch {
      /* 换下一个 */
    }
  }
  // 未压缩的内容流：直接当文本
  return raw;
}

function pdfFallbackText(buf) {
  const parts = [];
  for (const raw of collectPdfStreams(buf)) {
    const content = decodePdfStream(raw);
    if (!content) continue;
    const s = content.toString('latin1');
    if (!/T[jJ]/.test(s)) continue; // 不是内容流（字体/图片等）
    const t = contentStreamToText(s);
    if (t.trim()) parts.push(t);
  }
  return parts.join('\n');
}

function isOpChar(c) {
  return (
    (c >= 0x41 && c <= 0x5a) || // A-Z
    (c >= 0x61 && c <= 0x7a) || // a-z
    c === 0x2a || // *
    c === 0x27 || // '
    c === 0x22 //   "
  );
}

function isNumStart(c) {
  return (c >= 0x30 && c <= 0x39) || c === 0x2e || c === 0x2d || c === 0x2b;
}

function readPdfNumber(s, start) {
  let i = start;
  while (i < s.length && isNumStart(s.charCodeAt(i))) i++;
  const value = Number(s.slice(start, i));
  return { value: Number.isFinite(value) ? value : 0, next: i };
}

function readPdfLiteralString(s, start) {
  let i = start + 1;
  let depth = 1;
  let value = '';
  while (i < s.length) {
    const ch = s[i];
    if (ch === '\\') {
      const nx = s[i + 1];
      if (nx === undefined) break;
      if (nx === 'n') {
        value += '\n';
        i += 2;
        continue;
      }
      if (nx === 'r') {
        value += '\r';
        i += 2;
        continue;
      }
      if (nx === 't') {
        value += '\t';
        i += 2;
        continue;
      }
      if (nx === 'b' || nx === 'f') {
        i += 2;
        continue;
      }
      if (nx === '\n' || nx === '\r') {
        i += nx === '\r' && s[i + 2] === '\n' ? 3 : 2;
        continue;
      }
      if (nx >= '0' && nx <= '7') {
        let oct = '';
        let k = i + 1;
        while (k < s.length && oct.length < 3 && s[k] >= '0' && s[k] <= '7') {
          oct += s[k];
          k++;
        }
        value += String.fromCharCode(parseInt(oct, 8) & 0xff);
        i = k;
        continue;
      }
      value += nx;
      i += 2;
      continue;
    }
    if (ch === '(') {
      depth++;
      value += ch;
      i++;
      continue;
    }
    if (ch === ')') {
      depth--;
      i++;
      if (depth === 0) break;
      value += ch;
      continue;
    }
    value += ch;
    i++;
  }
  return { value, next: i };
}

function readPdfHexString(s, start) {
  let i = start + 1;
  let hex = '';
  while (i < s.length && s[i] !== '>') {
    const ch = s[i];
    if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F')) hex += ch;
    i++;
  }
  if (hex.length % 2) hex += '0';
  let value = '';
  for (let k = 0; k < hex.length; k += 2) {
    value += String.fromCharCode(parseInt(hex.slice(k, k + 2), 16));
  }
  return { value, next: i + 1 };
}

/** 极简内容流解析：只关心 Tj / TJ / ' / " / Td / T* / ET 这几个排版指令 */
function contentStreamToText(s) {
  let out = '';
  const pending = [];
  const nums = [];
  let i = 0;
  const n = s.length;

  while (i < n) {
    const c = s.charCodeAt(i);

    if (c === 0x28) {
      const r = readPdfLiteralString(s, i);
      pending.push(r.value);
      i = r.next;
      continue;
    }
    if (c === 0x3c) {
      if (s[i + 1] === '<') {
        i += 2;
        continue;
      }
      const r = readPdfHexString(s, i);
      pending.push(r.value);
      i = r.next;
      continue;
    }
    if (c === 0x3e) {
      i += s[i + 1] === '>' ? 2 : 1;
      continue;
    }
    if (c === 0x25) {
      while (i < n && s[i] !== '\n' && s[i] !== '\r') i++;
      continue;
    }
    if (c === 0x5b || c === 0x5d) {
      if (c === 0x5b) nums.length = 0;
      i++;
      continue;
    }
    if (isNumStart(c)) {
      const r = readPdfNumber(s, i);
      nums.push(r.value);
      i = r.next;
      continue;
    }
    if (isOpChar(c)) {
      let j = i;
      while (j < n && isOpChar(s.charCodeAt(j))) j++;
      const op = s.slice(i, j);
      i = j;

      if (op === 'Tj' || op === 'TJ') {
        out += pending.join('');
      } else if (op === "'" || op === '"') {
        out += '\n' + pending.join('');
      } else if (op === 'T*' || op === 'ET') {
        out += '\n';
      } else if (op === 'Td' || op === 'TD') {
        const ty = nums.length >= 2 ? nums[nums.length - 1] : 0;
        const tx = nums.length >= 2 ? nums[nums.length - 2] : 0;
        if (ty <= -0.5) out += '\n';
        else if (tx >= 1) out += ' ';
      }
      pending.length = 0;
      nums.length = 0;
      continue;
    }
    i++;
  }

  out += pending.join('');
  return out;
}

/* -------------------------------------------------------------------------- */
/* .doc —— 旧版 OLE 二进制，只能尽力而为                                        */
/* -------------------------------------------------------------------------- */

function extractDoc(buf) {
  const warnings = [
    '旧版 .doc 是 OLE 二进制格式，这里只做「尽力而为」的抽取；建议另存为 .docx 或 .txt 保证质量',
  ];
  const utf16 = utf16Runs(buf);
  const ascii = asciiRuns(buf.toString('latin1'));
  const text = score(utf16) >= score(ascii) ? utf16 : ascii;
  return { text, warnings };
}

function isTextishCodeUnit(cu) {
  if (cu === 9 || cu === 10 || cu === 13) return true;
  if (cu >= 0x20 && cu < 0xd800) return true; // 含中文/全角，排除代理区
  return false;
}

function utf16Runs(buf) {
  const parts = [];
  let cur = '';
  for (let i = 0; i + 1 < buf.length; i += 2) {
    const cu = buf.readUInt16LE(i);
    if (isTextishCodeUnit(cu)) {
      cur += String.fromCharCode(cu);
    } else {
      if (cur.trim().length >= 4) parts.push(cur);
      cur = '';
    }
  }
  if (cur.trim().length >= 4) parts.push(cur);
  return parts.join('\n');
}

function asciiRuns(s) {
  const parts = [];
  let cur = '';
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c === 9 || c === 10 || c === 13 || (c >= 32 && c < 127)) {
      cur += s[i];
    } else {
      if (cur.trim().length >= 8) parts.push(cur);
      cur = '';
    }
  }
  if (cur.trim().length >= 8) parts.push(cur);
  return parts.join('\n');
}

/** 粗略打分：可读字符越多越像正文 */
function score(text) {
  let n = 0;
  for (const ch of text) {
    const c = ch.codePointAt(0);
    if ((c >= 0x4e00 && c <= 0x9fff) || (c >= 0x41 && c <= 0x7a)) n += 2;
    else if (c >= 0x20 && c <= 0x7e) n += 1;
  }
  return n;
}
