/**
 * args.js —— 复刻 nanoGPT 的 configurator.py 行为
 *
 * Python 版用法：
 *   python train.py config/train_shakespeare_char.py --device=cpu --block_size=64
 * 即「第一个非 -- 开头的参数是配置文件，其余 --key=value 覆盖配置项」。
 * 这里保持完全一样的命令行习惯，方便你对照着跑。
 */

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

/** 把字符串字面量解析成 JS 值，规则尽量贴近 Python 的 ast.literal_eval + 字符串回退 */
function parseValue(raw) {
  const s = raw.trim();
  if (s === 'True' || s === 'true') return true;
  if (s === 'False' || s === 'false') return false;
  if (s === 'None' || s === 'null') return null;
  if (/^-?\d+$/.test(s)) return parseInt(s, 10);
  if (/^-?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s)) return parseFloat(s);
  // 'xxx' / "xxx" / 'xxx' 这类带引号的字符串
  if (/^'.*'$/.test(s) || /^".*"$/.test(s)) return s.slice(1, -1);
  return s; // 裸字符串，例如 out-shakespeare-char
}

/**
 * @param {string[]} argv process.argv.slice(2)
 * @returns {{configPath: string|null, overrides: Record<string, any>}}
 */
export function parseArgs(argv) {
  let configPath = null;
  const overrides = {};
  for (const arg of argv) {
    if (arg.startsWith('--')) {
      const body = arg.slice(2);
      const eq = body.indexOf('=');
      if (eq === -1) overrides[body] = true; // 只有开关，例如 --eval_only
      else overrides[body.slice(0, eq)] = parseValue(body.slice(eq + 1));
    } else if (configPath === null) {
      configPath = arg;
    }
  }
  return { configPath, overrides };
}

/** 动态 import 一个 JS 配置文件，取出它的 default 导出（相当于 exec(open(config).read())） */
export async function loadConfigFile(configPath) {
  const abs = path.resolve(process.cwd(), configPath);
  if (!fs.existsSync(abs)) throw new Error(`配置文件不存在: ${abs}`);
  const mod = await import(pathToFileURL(abs).href);
  const cfg = mod.default ?? mod.config;
  if (!cfg || typeof cfg !== 'object') {
    throw new Error(`配置文件 ${configPath} 必须 export default {...}`);
  }
  return cfg;
}

/** 合并：默认值 <- 配置文件 <- 命令行覆盖 */
export async function buildConfig(defaults, argv) {
  const { configPath, overrides } = parseArgs(argv);
  const cfg = { ...defaults };
  if (configPath) Object.assign(cfg, await loadConfigFile(configPath));
  Object.assign(cfg, overrides);
  return { cfg, configPath, overrides };
}
