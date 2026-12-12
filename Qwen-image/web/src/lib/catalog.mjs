import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { posix, resolve, join } from 'node:path';

// Astro relocates this module during prerendering. Package scripts always run
// from web/, so preserve a cwd fallback instead of resolving a bundled URL.
export const contentRoot = [fileURLToPath(new URL('../../../', import.meta.url)), resolve(process.cwd(), '..')]
  .find((candidate) => existsSync(join(candidate, '专项优化案例/README.md')));
if (!contentRoot) throw new Error('Cannot locate Qwen-Image content. Run the package scripts from web/.');
export const sections = [
  { id: 'modeling', number: '01', title: '原始建模与技术解析', description: '围绕研究目的梳理技术问题，结合资料、数据和代码逐项补充答案。', topics: '研究目的 · 问题 · 答案' },
  { id: 'reproduction', number: '02', title: '源码复现', description: '从论文概念走到真实代码，建立可核对的复现基线。', topics: '版本锁定 · 代码映射 · 复现记录' },
  { id: 'training', number: '03', title: '训练与部署', description: '组织环境、数据、训练、评测与推理服务的通用链路。', topics: '数据制作 · 训练 · 推理 · 部署' },
  { id: 'specialization', number: '04', title: '专项训练', description: '针对一个具体弱项，研究数据、训练方法和有效性。', topics: '16 个案例 · LoRA · 蒸馏 · 控制' },
  { id: 'product', number: '05', title: '产品侧', description: '把模型能力放回用户任务，研究交互、交付与成本。', topics: '场景 · 工作流 · 质量 · 商业验证' },
];

const entry = (id, file, title, description, section, number = null, itemId = '', draft = false) =>
  ({ id, file, title, description, section, number, itemId, draft });

// The index owns the question titles and selects one Markdown file per answer.
const indexFile = 'Qwen-Image-2.1与3.0_技术问题与数据资料索引.md';
const indexText = readFileSync(join(contentRoot, indexFile), 'utf8');
export const datasetCount = (indexText.match(/^\| D\d+ \|/gm) || []).length;
const existingRoutes = {
  T01: 'training/data-sources', T02: 'training/data-quality', T07: 'training/matting-data',
  T08: 'training/editing-data', T13: 'training/retouching-data',
};
const seen = new Set();
export const questions = indexText.split(/\r?\n/)
  .filter((line) => /^\|\s*(?:P(?:21|30)-|T)\d+\s*\|/.test(line))
  .map((line) => {
    const [, itemId, question, detail, , answer] = line.split('|').map((cell) => cell.trim());
    if (seen.has(itemId)) throw new Error(`Duplicate question: ${itemId}`);
    seen.add(itemId);
    const section = itemId.startsWith('T') ? 'training' : 'modeling';
    if (/^待填(?:写)?$/.test(answer)) return { itemId, question, section, doc: null };
    const file = answer?.match(/^\[[^\]]+\]\(([^)]+\.md)\)$/)?.[1];
    if (!file?.startsWith(itemId + '_')) throw new Error(`Check answer link for ${itemId}: ${answer}`);
    const title = `${itemId} ${question}`;
    const heading = readFileSync(join(contentRoot, file), 'utf8').split('\n', 1)[0].trim();
    if (heading !== '# ' + title) throw new Error(`Expected "# ${title}" in ${file}`);
    const route = existingRoutes[itemId] || section + '/' + itemId.toLowerCase();
    const doc = entry(route, file, title, detail, section, null, itemId, answer.includes('初稿'));
    return { itemId, question, section, doc };
  });
const answersFor = (section) => questions.flatMap((q) => q.section === section && q.doc ? [q.doc] : []);
export const trainingQuestions = questions.filter((q) => q.section === 'training');
export const modelQuestionCount = questions.length - trainingQuestions.length;
const caseDescriptions = [
  '从解码器定位棋盘格纹理与 FP16 数值异常。',
  '拆开 LoRA 与采样设置各自带来的变化。',
  '38 对图像的窄任务微调，关注曝光与保真。',
  '日常手机摄影风格，区分风格与真实性。',
  '角色保持与真人化，分别定义修改边界。',
  '多视角训练数据、相机指令与姿态评测。',
  '涂鸦轮廓变成物体，读懂基座与六步对照。',
  '框选消除，同时核对背景与未选中的对象。',
  '从当前画面生成下一镜，观察连续编辑漂移。',
  '全景补全的数据构造与左右接缝问题。',
  '六步预览如何交换速度、纹理与文字质量。',
  '区分四步蒸馏、RL 与完整 Transformer。',
  'PDD 的配套执行逻辑与四次函数评估。',
  '两步编辑的适用场景与固定采样节点。',
  '多任务蒸馏，以及不能忽视的文字退化。',
  '线稿、姿态和局部重绘的结构控制。',
];
const caseFiles = readdirSync(join(contentRoot, '专项优化案例'))
  .filter((file) => /^\d{2}_.*\.md$/.test(file)).sort();
const caseDefinitions = caseFiles.map((file) => {
  const number = Number(file.slice(0, 2));
  const title = readFileSync(join(contentRoot, '专项优化案例', file), 'utf8')
    .split('\n').find((line) => line.startsWith('# '))?.replace(/^#\s*\d+\s*[｜|]\s*/, '').trim()
    || file.replace(/^\d+_/, '').replace(/\.md$/, '');
  return entry(`cases/${String(number).padStart(2, '0')}`, `专项优化案例/${file}`, title,
    caseDescriptions[number - 1] || '专项问题、公开证据与待验证方案。', 'specialization', number);
});

export const definitions = [
  entry('start', '阅读指南.md', '阅读指南', '沿着五条主线组织问题、代码、训练与产品研究。', 'meta'),
  entry('modeling', '主线/01_原始建模与技术解析.md', '原始建模与技术解析', sections[0].description, 'modeling'),
  entry('theory/problems', indexFile, '技术问题与资料索引（填写中）', `${modelQuestionCount} 项能力问题、${trainingQuestions.length} 项训练主题、${datasetCount} 个数据入口。每道题对应一份独立文档。`, 'modeling'),
  ...answersFor('modeling'),
  entry('reproduction', '主线/02_源码复现.md', '源码复现', sections[1].description, 'reproduction'),
  entry('code/integration', 'code/README.md', 'LightX2V 接入', '完整主仓库、浅历史、版本锁定与外层配置。', 'reproduction'),
  entry('code/map', 'code/READING_MAP.md', '从问题定位到代码', '训练、推理、数据预处理与模型适配的阅读入口。', 'reproduction'),
  entry('training', '主线/03_训练与部署.md', '训练与部署', sections[2].description, 'training'),
  ...answersFor('training'),
  entry('training/mmart-ppr10k', 'D25_MMArt-PPR10k_指令与修图参数配对.md', 'D25 MMArt-PPR10k：指令与修图参数配对', 'PPR10K 衍生配对、Lightroom 配置、三对审样与使用判断。', 'training', null, 'D25'),
  entry('code/experiments', 'code/experiments/README.md', '实验配置与数据字段', '沿用上游训练入口，独立管理实验。', 'training'),
  entry('research/evaluation', '专项优化案例/评测与数据设计.md', '评测与数据设计', '基线、任务指标、数据划分与训练记录。', 'training'),
  entry('specialization', '主线/04_专项训练.md', '专项训练', sections[3].description, 'specialization'),
  entry('cases', '专项优化案例/README.md', '专项案例总览', '按画质、编辑、结构和速度选择研究对象。', 'specialization'),
  ...caseDefinitions,
  entry('product', '主线/05_产品侧.md', '产品侧', sections[4].description, 'product'),
  entry('research/candidates', '专项优化案例/候选与排除记录.md', '候选与版本边界', '哪些项目能用来研究 2.1，哪些还缺证据。', 'meta'),
  entry('research/sources', '专项优化案例/sources/README.md', '来源与版本快照', '模型卡、固定提交、资料出处与许可边界。', 'meta'),
  entry('theory/overview', 'Qwen-Image_技术拆解与六项能力落地.md', '早期综合草稿（未人工审校）', '技术与产品综合草稿；逐项研究从技术问题与资料索引进入。', 'archive'),
];

const routeByFile = new Map(definitions.map((doc) => [doc.file, doc.id]));
routeByFile.set('专项优化案例索引.md', 'cases');
const encodePath = (value) => value.split('/').map(encodeURIComponent).join('/');
export const assetKey = (file) => {
  if (file === 'code/upstream/LightX2V' || file.startsWith('code/upstream/LightX2V/')) return 'lightx2v/' + file.slice('code/upstream/LightX2V'.length).replace(/^\//, '');
  if (file === 'Qwen-Image-2.1' || file.startsWith('Qwen-Image-2.1/')) return 'qwen-official/' + file.slice('Qwen-Image-2.1'.length).replace(/^\//, '');
  return 'research/' + file;
};
export function resolveContentLink(file, target, base = '/', image = false) {
  if (/^(?:[a-z][a-z\d+.-]*:|#|\/)/i.test(target)) return target;
  const match = target.match(/^([^?#]*)(\?[^#]*)?(#.*)?$/);
  if (!match) return target;
  let pathname;
  try { pathname = decodeURIComponent(match[1]); } catch { pathname = match[1]; }
  const name = posix.normalize(posix.join(posix.dirname(file), pathname));
  const prefix = '/' + base.split('/').filter(Boolean).join('/');
  const url = (suffix) => (prefix === '/' ? '/' : prefix + '/') + suffix;
  if (routeByFile.has(name)) return url(routeByFile.get(name) + '/') + (match[3] || '');
  if (/\.pdf$/i.test(name)) return url('files/documents/' + encodePath(name)) + (match[3] || '');
  const key = assetKey(name);
  if (image || /\.(?:png|jpe?g|gif|webp|svg|mp4|mp3)$/i.test(name)) return url('files/source/' + encodePath(key));
  return url('code/source/') + '?' + new URLSearchParams({ file: key }).toString() + (match[3] || '');
}
