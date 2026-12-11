const base = import.meta.env.BASE_URL.replace(/\/?$/, '/');
const read = (key: string) => { try { return localStorage.getItem(key); } catch { return null; } };
const write = (key: string, value: string) => { try { localStorage.setItem(key, value); } catch {} };
const $ = <T extends Element = HTMLElement>(selector: string) => document.querySelector<T>(selector);
const all = <T extends Element = HTMLElement>(selector: string) => Array.from(document.querySelectorAll<T>(selector));

// Native dialogs handle focus trapping, Escape and focus restoration.
const menu = $<HTMLDialogElement>('#book-menu')!;
const searchDialog = $<HTMLDialogElement>('#search-dialog')!;
all('[data-open-menu]').forEach((button) => button.addEventListener('click', () => { if (!menu.open) menu.showModal(); }));
all<HTMLDialogElement>('dialog').forEach((dialog) => {
  dialog.querySelectorAll('[data-close-dialog]').forEach((button) => button.addEventListener('click', () => dialog.close()));
  dialog.addEventListener('click', (event) => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });
});

// Preferences are local to the browser; reading never requires an account.
const themeButton = $('[data-theme-toggle]')!;
function syncThemeLabel() {
  const dark = document.documentElement.dataset.theme === 'dark';
  themeButton.setAttribute('aria-label', dark ? '切换浅色模式' : '切换深色模式');
  $('meta[name="theme-color"]')?.setAttribute('content', dark ? '#171d19' : '#f7f6f1');
}
themeButton.addEventListener('click', () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next;
  write('qwen-reader-theme', next);
  syncThemeLabel();
});
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (event) => {
  if (read('qwen-reader-theme')) return;
  document.documentElement.dataset.theme = event.matches ? 'dark' : 'light';
  syncThemeLabel();
});
syncThemeLabel();

let size = Number(read('qwen-reader-size')) || 18;
size = Math.max(16, Math.min(24, size));
function updateSize() {
  document.documentElement.style.setProperty('--reading-size', `${size}px`);
  all('[data-font-label]').forEach((label) => { label.textContent = String(size); });
  all<HTMLButtonElement>('[data-font-size]').forEach((button) => {
    button.disabled = (button.dataset.fontSize === '-1' && size <= 16) || (button.dataset.fontSize === '1' && size >= 24);
  });
}
all<HTMLButtonElement>('[data-font-size]').forEach((button) => button.addEventListener('click', () => {
  const delta = Number(button.dataset.fontSize);
  size = delta === 0 ? 18 : Math.max(16, Math.min(24, size + delta));
  write('qwen-reader-size', String(size));
  updateSize();
}));
updateSize();

// Load the static search index on first use, then ignore stale async results.
type SearchResult = { url: string; meta: { title?: string }; excerpt: string };
type SearchIndex = { options: (options: { baseUrl: string }) => Promise<void>; search: (query: string) => Promise<{ results: { data: () => Promise<SearchResult> }[] }> };
let indexPromise: Promise<SearchIndex> | undefined;
const input = $<HTMLInputElement>('#search-input')!;
const results = $('#search-results')!;
const status = $('#search-status')!;
let generation = 0;
let timer = 0;
async function search() {
  const version = ++generation;
  const query = input.value.trim();
  results.replaceChildren();
  if (!query) { status.textContent = '搜索问题、案例、数据集与代码入口'; return; }
  status.textContent = '正在查找…';
  try {
    indexPromise ||= import(/* @vite-ignore */ `${base}pagefind/pagefind.js`).then(async (index) => {
      await index.options({ baseUrl: base });
      return index;
    }).catch((error) => { indexPromise = undefined; throw error; });
    const index = await indexPromise;
    const response = await index.search(query);
    const matches = await Promise.all(response.results.slice(0, 12).map((result) => result.data()));
    if (version !== generation) return;
    status.textContent = response.results.length ? `找到 ${response.results.length} 页相关内容${response.results.length > 12 ? '，显示前 12 项' : ''}` : '没有找到相关内容，试试更短的关键词。';
    for (const match of matches) {
      const item = document.createElement('li');
      const link = document.createElement('a');
      link.href = match.url;
      const title = document.createElement('h3');
      title.textContent = match.meta.title || '阅读文档';
      const excerpt = document.createElement('p');
      // Pagefind escapes the indexed document and inserts only its own <mark> tags.
      excerpt.innerHTML = match.excerpt;
      link.append(title, excerpt);
      item.append(link);
      results.append(item);
    }
  } catch {
    if (version === generation) status.textContent = '暂时无法搜索，请稍后重试。你也可以通过目录阅读。';
  }
}
function openSearch() {
  if (!searchDialog.open) searchDialog.showModal();
  input.focus();
}
all('[data-open-search]').forEach((button) => button.addEventListener('click', openSearch));
input.addEventListener('input', () => { clearTimeout(timer); timer = window.setTimeout(search, 160); });
input.addEventListener('keydown', (event) => {
  const first = results.querySelector<HTMLAnchorElement>('a');
  if (event.key === 'ArrowDown' && first) { event.preventDefault(); first.focus(); }
  if (event.key === 'Enter' && first) { event.preventDefault(); first.click(); }
});
results.addEventListener('keydown', (event) => {
  const links = all<HTMLAnchorElement>('#search-results a');
  const index = links.indexOf(document.activeElement as HTMLAnchorElement);
  if (event.key === 'ArrowDown') { event.preventDefault(); links[Math.min(index + 1, links.length - 1)]?.focus(); }
  if (event.key === 'ArrowUp') { event.preventDefault(); if (index <= 0) input.focus(); else links[index - 1]?.focus(); }
});
document.addEventListener('keydown', (event) => {
  const target = event.target as HTMLElement;
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') { event.preventDefault(); if (searchDialog.open) searchDialog.close(); else openSearch(); }
  else if (event.key === '/' && !/INPUT|TEXTAREA|SELECT/.test(target.tagName) && !target.isContentEditable && !$('dialog[open]')) { event.preventDefault(); openSearch(); }
});

// Copy the real code text, excluding the toolbar and syntax-highlighting markup.
all<HTMLPreElement>('.prose pre').forEach((pre) => {
  if (pre.querySelector('.katex')) return;
  const code = pre.querySelector('code');
  if (!code) return;
  const shell = document.createElement('div');
  shell.className = 'code-shell';
  const header = document.createElement('div');
  header.className = 'code-header';
  const language = document.createElement('span');
  language.textContent = (pre.dataset.language || code.className.match(/language-([\w+-]+)/)?.[1] || '代码').toUpperCase();
  const copy = document.createElement('button');
  copy.className = 'copy-code';
  copy.textContent = '复制代码';
  copy.setAttribute('aria-label', '复制代码');
  copy.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(code.textContent || ''); copy.textContent = '已复制'; }
    catch { copy.textContent = '请手动选择复制'; }
    window.setTimeout(() => { copy.textContent = '复制代码'; }, 1800);
  });
  header.append(language, copy);
  pre.before(shell);
  shell.append(header, pre);
});

// Keep original diagrams on a white surface, with explicit fit and zoom controls.
const figureDialog = $<HTMLDialogElement>('#figure-dialog')!;
const figureImage = figureDialog.querySelector<HTMLImageElement>('img')!;
const stage = figureDialog.querySelector<HTMLElement>('.figure-stage')!;
let scale = 1;
let originalWidth = 1000;
let originalHeight = 700;
function fitFigure() {
  const style = getComputedStyle(stage);
  const availableWidth = stage.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
  const availableHeight = stage.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
  const fit = Math.min(originalWidth, availableWidth, availableHeight * originalWidth / originalHeight);
  figureImage.style.width = `${Math.max(1, fit) * scale}px`;
}
all<HTMLImageElement>('.prose figure > img').forEach((image) => {
  const button = document.createElement('button');
  button.className = 'figure-open';
  button.setAttribute('aria-label', `放大图片：${image.alt}`);
  image.before(button);
  button.append(image);
  button.addEventListener('click', () => {
    originalWidth = Number(image.getAttribute('width')) || image.naturalWidth || 1000;
    originalHeight = Number(image.getAttribute('height')) || image.naturalHeight || 700;
    scale = 1;
    figureImage.alt = image.alt;
    $('#figure-title')!.textContent = image.alt;
    figureImage.onload = fitFigure;
    figureImage.src = image.currentSrc || image.src;
    figureDialog.showModal();
    fitFigure();
    stage.scrollTo(0, 0);
  });
});
all<HTMLElement>('[data-zoom]').forEach((button) => button.addEventListener('click', () => {
  scale = button.dataset.zoom === 'fit' ? 1 : Math.max(.5, Math.min(5, scale * (button.dataset.zoom === 'in' ? 1.5 : 1 / 1.5)));
  fitFigure();
}));
new ResizeObserver(() => { if (figureDialog.open) fitFigure(); }).observe(stage);

// Save a heading and relative offset, so a later font-size change can still resume.
type Position = { id: string; title: string; progress: number; heading: string; offset: number; scroll: number; time: number };
const positionKey = 'qwen-reader-positions-v1';
function positions(): Record<string, Position> {
  try { const value = JSON.parse(read(positionKey) || '{}'); return value && typeof value === 'object' && !Array.isArray(value) ? value : {}; } catch { return {}; }
}
const allowedIds = new Set<string>(JSON.parse(document.getElementById('reader-catalog')?.textContent || '[]'));
const last = Object.values(positions()).filter((p) => p && allowedIds.has(p.id) && typeof p.title === 'string').sort((a, b) => b.time - a.time)[0];
const continuation = $<HTMLAnchorElement>('#continue-reading');
if (continuation && last) {
  continuation.href = `${base}${last.id}/?resume=1`;
  $('[data-continue-title]')!.textContent = last.title;
  $('[data-continue-progress]')!.textContent = `已读 ${Math.round(last.progress || 0)}%`;
  continuation.hidden = false;
}
const article = $('article[data-pagefind-body]');
if (article) {
  const id = document.body.dataset.document!;
  const title = document.body.dataset.documentTitle!;
  const saved = positions()[id];
  const resumeButton = $<HTMLButtonElement>('[data-resume-position]')!;
  const headings = all<HTMLHeadingElement>('.prose h2[id], .prose h3[id]').filter((h) => !h.closest('.footnotes'));
  const tocLinks = all<HTMLAnchorElement>('[data-toc]');
  const bar = $('.reading-progress span')!;
  let active = headings[0];
  let pending = false;
  let lastSave = 0;
  const docY = (element: Element) => element.getBoundingClientRect().top + scrollY;
  function resume() {
    if (!saved || !Number.isFinite(saved.scroll)) return;
    const heading = saved.heading ? document.getElementById(saved.heading) : null;
    const target = heading ? docY(heading) + (saved.offset || 0) : saved.scroll;
    scrollTo({ top: Math.max(0, target), behavior: 'auto' });
    resumeButton.hidden = true;
  }
  if (saved && saved.scroll > 300 && saved.progress < 99 && !location.hash) {
    resumeButton.textContent = `回到上次读到的位置 · ${Math.round(saved.progress)}% →`;
    resumeButton.hidden = false;
    resumeButton.addEventListener('click', resume);
    if (new URLSearchParams(location.search).get('resume') === '1') requestAnimationFrame(() => requestAnimationFrame(resume));
  }
  function updateReading(forceSave = false) {
    if (!article) return;
    const start = docY(article);
    const end = start + article.getBoundingClientRect().height - innerHeight;
    const progress = Math.max(0, Math.min(100, (scrollY - start) / Math.max(1, end - start) * 100));
    bar.style.width = `${progress}%`;
    active = headings[0];
    for (const heading of headings) { if (heading.getBoundingClientRect().top <= 135) active = heading; else break; }
    for (const link of tocLinks) {
      if (link.dataset.toc === active?.id) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
    if ((forceSave || Date.now() - lastSave > 900) && scrollY > 100) {
      const current = positions();
      current[id] = { id, title, progress, heading: active?.id || '', offset: active ? scrollY - docY(active) : 0, scroll: scrollY, time: Date.now() };
      write(positionKey, JSON.stringify(current));
      lastSave = Date.now();
    }
  }
  addEventListener('scroll', () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { updateReading(); pending = false; });
  }, { passive: true });
  addEventListener('resize', () => updateReading());
  addEventListener('pagehide', () => updateReading(true));
  document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden') updateReading(true); });
  all<HTMLAnchorElement>('.mobile-toc a').forEach((link) => link.addEventListener('click', () => { $('.mobile-toc')?.removeAttribute('open'); }));
  updateReading();
}
