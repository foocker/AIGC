import assert from 'node:assert/strict';
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { load } from 'cheerio';
import { definitions } from '../src/lib/catalog.mjs';

const root = fileURLToPath(new URL('../dist/', import.meta.url));
const base = (process.env.BASE_PATH || '/').replace(/\/?$/, '/');
const origin = 'http://reader.test';
async function walk(directory) {
  const result = [];
  for (const item of await readdir(directory, { withFileTypes: true })) {
    if (['files', 'pagefind', '_astro'].includes(item.name)) continue;
    const file = path.join(directory, item.name);
    if (item.isDirectory()) result.push(...await walk(file));
    else if (item.name.endsWith('.html')) result.push(file);
  }
  return result;
}
const files = await walk(root);
assert.equal(files.length, definitions.length + 3, 'reader documents, homepage, source browser and 404');
const parsed = new Map();
for (const file of files) parsed.set(file, load(await readFile(file, 'utf8')));
const sourceIndex = JSON.parse(await readFile(path.join(root, 'source-files.json'), 'utf8'));
const sourceKeys = new Set(sourceIndex.files.map((file) => file.key));
const errors = [];
let count = 0;
for (const [file, $] of parsed) {
  const relative = path.relative(root, file).replaceAll(path.sep, '/').replace(/index\.html$/, '');
  const context = new URL(base + relative, origin);
  assert.equal($('h1').length, 1, `one h1: ${relative}`);
  assert.equal($('main').length, 1, `one main: ${relative}`);
  assert.equal($('html').attr('lang'), 'zh-CN');
  if ($('.katex-error').length) errors.push(`invalid math: ${relative}`);
  for (const element of $('a[href], img[src], script[src], link[href]').toArray()) {
    const raw = $(element).attr('href') || $(element).attr('src');
    if (!raw || /^(mailto:|data:|tel:|javascript:)/.test(raw)) continue;
    const target = new URL(raw, context);
    if (target.origin !== origin) continue;
    if (!target.pathname.startsWith(base)) { errors.push(`link outside base: ${raw}`); continue; }
    let dest = path.join(root, decodeURIComponent(target.pathname.slice(base.length)));
    try { if ((await stat(dest)).isDirectory()) dest = path.join(dest, 'index.html'); await stat(dest); }
    catch { errors.push(`missing ${raw} from ${relative}`); continue; }
    if (target.pathname.endsWith('/code/source/') && target.searchParams.has('file')) {
      const key = target.searchParams.get('file');
      if (!sourceKeys.has(key) && ![...sourceKeys].some((candidate) => candidate.startsWith(key.replace(/\/?$/, '/')))) errors.push(`missing source key ${key} from ${relative}`);
    } else if (target.hash && parsed.has(dest)) {
      const id = decodeURIComponent(target.hash.slice(1));
      if (!parsed.get(dest)('[id]').toArray().some((node) => parsed.get(dest)(node).attr('id') === id)) errors.push(`missing anchor ${raw} from ${relative}`);
    }
    count++;
  }
}
assert.ok(sourceKeys.has('lightx2v/lightx2v_train/train.py'));
assert.ok(sourceKeys.has('lightx2v/lightx2v_train/configs/train/flow/qwen_image_2_1_lora.yaml'));
await stat(path.join(root, 'pagefind/pagefind.js'));
assert.deepEqual(errors, []);
console.log(`Verified ${files.length} pages, ${count} local links/assets, ${sourceKeys.size} source files and search (base ${base}).`);
