import { defineConfig } from 'astro/config';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { readableMarkdown, chineseFootnotes } from './src/lib/markdown.mjs';

const base = process.env.BASE_PATH || '/';
export default defineConfig({
  site: process.env.SITE_URL || undefined,
  base,
  output: 'static',
  trailingSlash: 'always',
  devToolbar: { enabled: false },
  markdown: {
    processor: unified({
      remarkPlugins: [remarkMath, [readableMarkdown, { base }]],
      rehypePlugins: [chineseFootnotes, [rehypeKatex, { strict: false, throwOnError: false }]],
    }),
    shikiConfig: { themes: { light: 'github-light', dark: 'github-dark' } },
  },
});
