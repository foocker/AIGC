import { cp, mkdir, readFile, readdir, stat, writeFile } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = fileURLToPath(new URL('../../', import.meta.url));
const output = fileURLToPath(new URL('../public/', import.meta.url));
const lock = JSON.parse(await readFile(path.join(root, 'code/upstream.lock.json'), 'utf8'));
const items = [];
const textExtensions = new Set(['.md', '.py', '.yaml', '.yml', '.json', '.jsonl', '.toml', '.txt', '.sh', '.bash', '.ps1', '.mjs', '.js', '.ts', '.html', '.css', '.cpp', '.cc', '.c', '.h', '.hpp', '.cu', '.cuh', '.cmake', '.ini', '.cfg', '.lua', '.xmp']);
const imageExtensions = new Set(['.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg']);
const ignored = new Set(['.git', 'node_modules', '__pycache__', '.venv', 'web', 'dist', 'output_train', 'output_infer', 'runs', 'weights']);
const normalize = (value) => value.split(path.sep).join('/');
const git = (directory, ...args) => execFileSync('git', ['-C', directory, ...args], { encoding: 'utf8', maxBuffer: 12 * 1024 * 1024 }).trim();

async function add(source, key, origin = null) {
  const info = await stat(source);
  if (!info.isFile()) return;
  const relative = normalize(path.relative(root, source));
  if (path.extname(source).toLowerCase() === '.pdf') {
    const dest = path.join(output, 'files/documents', relative);
    await mkdir(path.dirname(dest), { recursive: true });
    await cp(source, dest);
    return;
  }
  const destination = path.join(output, 'files/source', key);
  await mkdir(path.dirname(destination), { recursive: true });
  // Pages artifacts cannot contain symlinks. Linux upstream checkouts contain
  // linked scripts, so publish their file contents instead of the link itself.
  await cp(source, destination, { dereference: true });
  const isText = textExtensions.has(path.extname(source).toLowerCase()) || /^(LICENSE|NOTICE|Dockerfile|Makefile|\.gitignore|\.gitmodules)$/.test(path.basename(source));
  if (isText && info.size <= 2 * 1024 * 1024) items.push({ key, name: path.basename(key), bytes: info.size, scope: key.split('/')[0], original: origin });
}

async function research(directory) {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    if (ignored.has(entry.name) || entry.name.startsWith('.')) continue;
    const file = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      if (file === path.join(root, 'Qwen-Image-2.1') || file === path.join(root, 'code/upstream')) continue;
      await research(file);
    } else if (textExtensions.has(path.extname(entry.name).toLowerCase()) || imageExtensions.has(path.extname(entry.name).toLowerCase()) || path.extname(entry.name) === '.pdf') {
      await add(file, 'research/' + normalize(path.relative(root, file)));
    }
  }
}

async function repository(directory, scope, source) {
  let revision;
  try { revision = git(directory, 'rev-parse', 'HEAD'); }
  catch { throw new Error(`Missing source checkout: ${directory}. From Qwen-image/, run python code/sync_upstream.py before building.`); }
  if (revision !== source.revision) {
    throw new Error(`Source revision differs from upstream.lock.json: ${directory}. Expected ${source.revision}, found ${revision}. Check your checkout before building.`);
  }
  if (git(directory, 'status', '--porcelain', '--untracked-files=no', '--ignore-submodules=all')) {
    throw new Error(`Tracked source files have local changes: ${directory}. Preserve your changes separately before building a pinned source snapshot.`);
  }
  const remote = source.url.replace(/\.git$/, '');
  const files = git(directory, 'ls-files', '-z').split('\0').filter(Boolean);
  for (const file of files) {
    const source = path.join(directory, file);
    // Submodules are directory entries; only the main repository's files are included.
    try { await add(source, scope + '/' + file, `${remote}/blob/${revision}/${file.split('/').map(encodeURIComponent).join('/')}`); }
    catch (error) { if (error.code !== 'ENOENT') throw error; }
  }
  return { scope, revision, repository: remote };
}

await mkdir(output, { recursive: true });
await research(root);
const repositories = [
  await repository(path.resolve(root, 'code', lock.source.checkout), 'lightx2v', lock.source),
  await repository(path.resolve(root, 'code', lock.reference_sources[0].checkout), 'qwen-official', lock.reference_sources[0]),
];
items.sort((a, b) => a.key.localeCompare(b.key, 'en'));
await writeFile(path.join(output, 'source-files.json'), JSON.stringify({ files: items, repositories }));
console.log(`Prepared ${items.length} readable source files, original documents and repository assets.`);
