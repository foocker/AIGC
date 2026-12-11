import type { MarkdownInstance } from 'astro';
import { definitions, sections } from './catalog.mjs';

export { sections };
export const repo = 'https://github.com/ModelTC/LightX2V';
export const base = import.meta.env.BASE_URL.replace(/\/?$/, '/');
export const url = (path = '') => base + path.replace(/^\//, '');

const sources = import.meta.glob<MarkdownInstance<Record<string, unknown>>>([
  '../../../*.md',
  '../../../主线/*.md',
  '../../../专项优化案例/*.md',
  '../../../专项优化案例/sources/README.md',
  '../../../code/*.md',
  '../../../code/experiments/README.md',
], { eager: true });

export const documents = definitions.map((definition) => {
  const source = sources[`../../../${definition.file}`];
  if (!source) throw new Error(`Missing source: ${definition.file}`);
  const raw = source.rawContent();
  const cjk = raw.match(/[\u3400-\u9fff]/g)?.length || 0;
  const words = raw.replace(/[\u3400-\u9fff]/g, ' ').split(/\s+/).filter(Boolean).length;
  return { ...definition, source, raw, href: url(definition.id + '/'), minutes: Math.max(1, Math.ceil(cjk / 400 + words / 220)) };
});
export const cases = documents.filter((doc) => doc.number !== null);
export type BookDocument = (typeof documents)[number];
