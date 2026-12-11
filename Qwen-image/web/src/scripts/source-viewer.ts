const base = import.meta.env.BASE_URL.replace(/\/?$/, '/');
type SourceFile = { key: string; name: string; bytes: number; scope: string; original: string | null };
type SourceIndex = { files: SourceFile[]; repositories: { scope: string; revision: string; repository: string }[] };
const el = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const filter = el<HTMLInputElement>('file-filter');
const scope = el<HTMLSelectElement>('source-scope');
const list = el<HTMLUListElement>('file-list');
const status = el('source-status');
const lines = el('source-lines');
const copy = el<HTMLButtonElement>('copy-source');
const raw = el<HTMLAnchorElement>('raw-source');
const upstream = el<HTMLAnchorElement>('upstream-source');
let index: SourceIndex;
let selected = '';
let content = '';
let request = 0;
const prefixes: Record<string, string> = {
  train: 'lightx2v/lightx2v_train/',
  inference: 'lightx2v/lightx2v/',
  rl: 'lightx2v/lightx2v_rl/',
  lightx2v: 'lightx2v/',
  'qwen-official': 'qwen-official/',
  research: 'research/',
  all: '',
};
function showFiles() {
  const query = filter.value.toLowerCase().trim();
  const matches = index.files.filter((file) => file.key.startsWith(prefixes[scope.value]) && file.key.toLowerCase().includes(query));
  list.replaceChildren();
  for (const file of matches.slice(0, 150)) {
    const item = document.createElement('li');
    const link = document.createElement('a');
    link.href = `${base}code/source/?${new URLSearchParams({ file: file.key })}`;
    link.textContent = file.key.replace(prefixes[scope.value], '');
    link.title = file.key;
    if (file.key === selected) link.setAttribute('aria-current', 'page');
    link.addEventListener('click', (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      void openFile(file.key, true);
    });
    item.append(link);
    list.append(item);
  }
  el('file-count').textContent = `${matches.length} 个文件${matches.length > 150 ? ' · 显示前 150 项，请缩小范围' : ''}`;
}
function highlightLine() {
  lines.querySelector('.selected-line')?.classList.remove('selected-line');
  const match = location.hash.match(/^#L(\d+)$/);
  if (!match) return;
  const line = document.getElementById('L' + match[1]);
  line?.classList.add('selected-line');
  line?.scrollIntoView({ block: 'center' });
}
async function openFile(key: string, navigate: boolean) {
  const version = ++request;
  const file = index.files.find((file) => file.key === key);
  lines.replaceChildren();
  content = '';
  copy.disabled = true;
  raw.hidden = true;
  upstream.hidden = true;
  if (!file) { status.textContent = '此文件未包含在阅读快照中。可查找其他文件，或回到代码导航。'; el('source-title').textContent = '没有找到文件'; return; }
  selected = key;
  if (navigate) history.pushState(null, '', `${base}code/source/?${new URLSearchParams({ file: key })}`);
  document.title = `${file.name} · Qwen-Image 源码`;
  el('source-title').textContent = file.name;
  el('source-path').textContent = key;
  el('source-meta').textContent = `${(file.bytes / 1024).toFixed(1)} KB`;
  const repo = index.repositories.find((repo) => repo.scope === file.scope);
  el('source-revision').textContent = repo ? `源码版本 ${repo.revision} · 主仓库快照，子模块按需获取` : '原始资料快照 · 许可及出处以文件中的说明为准';
  const path = `${base}files/source/${key.split('/').map(encodeURIComponent).join('/')}`;
  status.textContent = '正在读取源文件…';
  showFiles();
  try {
    const response = await fetch(path);
    if (!response.ok) throw new Error(String(response.status));
    const text = await response.text();
    if (version !== request) return;
    content = text;
    const rows = text.replace(/\r\n/g, '\n').split('\n');
    const fragment = document.createDocumentFragment();
    rows.forEach((row, i) => {
      const item = document.createElement('li');
      item.id = `L${i + 1}`;
      const number = document.createElement('a');
      number.href = `#L${i + 1}`;
      number.textContent = String(i + 1);
      number.setAttribute('aria-label', `第 ${i + 1} 行`);
      const code = document.createElement('code');
      code.textContent = row || ' ';
      item.append(number, code);
      fragment.append(item);
    });
    lines.append(fragment);
    el('source-meta').textContent = `${rows.length} 行 · ${(file.bytes / 1024).toFixed(1)} KB`;
    status.textContent = '单击行号可定位或分享。代码按原文显示。';
    raw.href = path;
    raw.hidden = false;
    if (file.original) { upstream.href = file.original; upstream.hidden = false; }
    copy.disabled = false;
    highlightLine();
  } catch {
    if (version === request) status.textContent = '读取失败。请刷新页面，或通过“上游”查看原始文件。';
  }
}
function loadLocation() {
  let key = new URLSearchParams(location.search).get('file') || 'lightx2v/lightx2v_train/train.py';
  if (!index.files.some((file) => file.key === key)) {
    const prefix = key.replace(/\/?$/, '/');
    const children = index.files.filter((file) => file.key.startsWith(prefix));
    if (children.length) { filter.value = key; key = children.find((file) => /README(?:_zh)?\.md$/.test(file.key))?.key || children[0].key; }
  }
  if (!key.startsWith(prefixes[scope.value])) scope.value = 'all';
  void openFile(key, false);
}
scope.addEventListener('change', showFiles);
filter.addEventListener('input', () => { if (index) showFiles(); });
addEventListener('popstate', loadLocation);
addEventListener('hashchange', highlightLine);
copy.addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(content); copy.textContent = '已复制'; }
  catch { copy.textContent = '请手动选择复制'; }
  setTimeout(() => { copy.textContent = '复制内容'; }, 1800);
});
fetch(base + 'source-files.json').then(async (response) => {
  if (!response.ok) throw new Error(String(response.status));
  index = await response.json();
  loadLocation();
}).catch(() => {
  status.textContent = '文件目录读取失败。请确认已运行构建前的资料准备脚本。';
  el('file-count').textContent = '目录暂时不可用';
});
