# Qwen-Image Astro 阅读器

包含分组目录、页内提纲、中文全文搜索、主题/字号调整、阅读进度恢复、代码复制、PDF 入口，以及固定版本源文件浏览。来源材料与代码以静态快照提供，不运行模型或训练代码。

首页与侧栏统一按五条主线组织：原始建模与技术解析、源码复现、训练与部署、专项训练、产品侧。各主线入口来自上一级 `主线/` 目录。原始建模以技术问题与资料索引为入口，每个条目关联独立答案文件；早期综合草稿保留为未审校备查材料，不进入主线目录与全文搜索。阅读指南、来源与候选记录放在共用资料入口。

## 本地启动

需要 Node.js **22.23.4 或以上**。首次恢复上游源码还需要 Python 3.10+ 和 Git。以下命令从 AIGC 仓库根目录开始。

上游仓库不随本项目提交。首次拉取或换机器时，先恢复 LightX2V 与 Qwen 官方源码（只下载固定版本源码，不下载模型）：

```bash
cd Qwen-image
python code/sync_upstream.py
cd web
npm ci
npm run build
npm run preview
```

源码已在本地时，直接运行：

```bash
cd Qwen-image/web
npm ci
npm run build
npm run preview
```

打开 **http://127.0.0.1:4322/**。全文搜索在 `build` 时生成。后续修改原 Markdown 后重新构建即可更新。

实时编辑预览：

```bash
npm run dev
```

开发模式用于预览正文修改。全文搜索请在 `npm run build` 之后用 `npm run preview` 检查。站点与已有 AI Agent 阅读器使用各自的端口和浏览器存储键。

Windows 可以在 `web/` 运行 `./start.ps1`。默认构建并启动预览，也可以使用 `-Mode dev` 进入开发模式。使用便携版 Node.js 时可通过 `-NodePath` 指定 `node.exe`。

## 部署到 GitHub Pages

已配置仓库根目录的工作流 [qwen-image-pages.yml](../../.github/workflows/qwen-image-pages.yml)，只构建和发布本阅读站。

1. 在 GitHub 仓库的 **Settings → Pages → Build and deployment** 中，将 **Source** 设为 **GitHub Actions**。
2. 提交 `Qwen-image/` 的修改和 `.github/workflows/qwen-image-pages.yml`，然后推送到 `main`。
3. 在 **Actions → Deploy Qwen-Image reader to Pages** 查看构建和部署结果，也可以通过 **Run workflow** 手动部署。

当前仓库 `foocker/AIGC` 的默认地址为 **https://foocker.github.io/AIGC/**。工作流自动读取 Pages 的站点地址和子路径；导航、中文搜索、PDF 与源码文件都使用同一前缀。更换仓库名或配置自定义域名时，无需改页面链接。

GitHub Actions 会按 `code/upstream.lock.json` 还原两个上游源码仓库，安装网页依赖，执行检查和构建，再发布 `web/dist/`。上游 checkout、`node_modules` 和 `dist` 继续忽略，均不需要提交。

## 数据来源与组织

- `src/lib/catalog.mjs`：目录、标题、分组、Markdown 路由和相对链接映射。编号专项案例自动加入目录。
- `src/lib/book.ts`：只导入声明范围内的原始 Markdown，不扫描完整上游仓库为文章。
- `scripts/prepare-assets.mjs`：准备 PDF、原始资料、LightX2V 和 Qwen 官方仓库的静态文件快照。排除 `.git`、虚拟环境等无关目录。
- `src/pages/code/source.astro`：在浏览器查找文件、阅读源码、按行定位、下载原文与跳转上游。
- `src/scripts/reader.ts`：阅读状态、全文搜索、主题、字号与代码复制。

当前收录的主线文档、案例、评测说明、代码导航均能直接阅读。未编排的 Markdown、JSON、Python、YAML 等链接进入源文件浏览器。新机器构建前需要还原 `../code/upstream/LightX2V` 和 `../Qwen-Image-2.1`，均由 `../code/sync_upstream.py` 按锁文件处理。

构建会核对两个仓库的 commit 与已跟踪文件状态；版本不符或源码有本地改动时停止，确保网页标注的上游提交与展示代码一致。已有静态构建可直接阅读，重新构建仍需要这两个本地源码目录。

## 提交范围

提交网页源码、`package.json`/`package-lock.json`、原始研究文档、必要 PDF、来源记录以及源码恢复脚本/锁文件。`node_modules`、`dist`、`.astro`、生成的 `public/files`/`source-files.json`、浏览器测试产物、上游 checkout、模型与本地数据均被忽略。原始 PDF 与构建时生成的副本分开管理。

## 检查

```bash
npm run check
npm run build
npm test
npm run test:browser
```

浏览器测试使用可用的 Chrome/Edge，或 Playwright 安装的 Chromium。`CHROME_PATH` 可指定浏览器可执行文件。

本地验证部署子路径时，构建和预览设置相同的 `BASE_PATH`（例如 `/AIGC/`）；`SITE_URL` 设置站点域名（例如 `https://foocker.github.io`）。GitHub Pages 工作流会自动传入这两个变量。本地启动仅供预览。

## 许可

阅读器样式与交互参考已有 AI Agent Astro 阅读器，相关复用代码保留 Apache-2.0 的 LICENSE 和 NOTICE。原文、模型卡、第三方仓库和 PDF 保留各自许可，不因进入网站而改换许可。
