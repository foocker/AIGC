import { test, expect } from '@playwright/test';

test('reading navigation, contents and narrow tables', async ({ page, isMobile }) => {
  await page.goto('./');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('理解图像模型');
  await expect(page.locator('.case-group li')).toHaveCount(16);
  await expect(page.locator('.pillar-card')).toHaveCount(5);
  await page.getByRole('link', { name: '开始阅读', exact: true }).click();
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('原始建模与技术解析');
  await page.goto('./theory/problems/');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
  if (isMobile) {
    await page.getByRole('button', { name: '打开阅读目录' }).click();
    await page.locator('#book-menu [data-section="specialization"] .nav-expand').click();
    await expect(page.locator('#book-menu [data-section="specialization"]')).toHaveAttribute('open', '');
    await page.locator('#book-menu').getByRole('link', { name: '07 涂鸦引导局部生成：Doodle-in LoRA' }).click();
  } else {
    await page.locator('.book-sidebar [data-section="specialization"] .nav-expand').click();
    await expect(page.locator('.book-sidebar [data-section="specialization"]')).toHaveAttribute('open', '');
    await page.locator('.book-sidebar').getByRole('link', { name: '07 涂鸦引导局部生成：Doodle-in LoRA' }).click();
  }
  await expect(page.getByRole('heading', { level: 1 })).toContainText('Doodle-in');
  await expect(page.locator('.prose table')).toBeVisible();
});

test('all five research tracks have working landing pages and consistent navigation', async ({ page }) => {
  const tracks = [
    ['modeling', '原始建模与技术解析'],
    ['reproduction', '源码复现'],
    ['training', '训练与部署'],
    ['specialization', '专项训练'],
    ['product', '产品侧'],
  ];
  await page.goto('./');
  await expect(page.locator('.reading-route ol > li')).toHaveCount(5);
  for (const [id, title] of tracks) {
    await page.goto('./');
    await page.locator(`.pillar-card[href$="/${id}/"]`).click();
    await expect(page.getByRole('heading', { level: 1 })).toHaveText(title);
    await expect(page.locator('.book-sidebar .nav-pillar')).toHaveCount(5);
    await expect(page.locator(`.book-sidebar [data-section="${id}"]`)).toHaveAttribute('open', '');
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
  }
});

test('training question IDs stay aligned across the index, answer pages and sidebar', async ({ page }) => {
  const answers = [
    ['T01', '预训练图文数据来自哪里、覆盖哪些领域', 'training/data-sources/'],
    ['T02', '数据清洗与质量控制', 'training/data-quality/'],
    ['T07', 'RGB/RGBA 与透明边缘训练数据', 'training/matting-data/'],
    ['T08', '图像编辑三元组如何制作', 'training/editing-data/'],
    ['T13', '风格、纹理、曝光和修复数据', 'training/retouching-data/'],
  ];
  for (const [id, title, route] of answers) {
    await page.goto('./theory/problems/');
    const row = page.locator('.prose tr').filter({ has: page.locator('td').getByText(id, { exact: true }) });
    await expect(row).toHaveCount(1);
    await expect(row.locator('td').nth(1)).toHaveText(title);
    const answerHref = new URL(route, new URL('../../', page.url())).pathname;
    await expect(row.locator('td').nth(4).getByRole('link')).toHaveAttribute('href', answerHref);
    await row.locator('td').nth(4).getByRole('link').click();
    await expect(page.getByRole('heading', { level: 1 })).toHaveText(`${id} ${title}`);
    const sidebarLink = page.locator(`.book-sidebar [data-section="training"] a[href$="${route}"]`);
    await expect(sidebarLink.locator('.nav-number')).toHaveText(id);
    await expect(sidebarLink.locator('.nav-number + span')).toHaveText(title);
    await page.locator('.article-meta').getByRole('link', { name: /查看 Markdown/ }).click();
    await expect(page).toHaveURL(new RegExp(`file=research%2F${id}_`));
  }
});

test('Chinese full text search and keyboard navigation', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('./');
  await page.getByRole('button', { name: '搜索全部资料', exact: true }).click();
  await page.getByRole('searchbox', { name: '搜索关键词' }).fill('曝光');
  await expect(page.locator('#search-results a').first()).toBeVisible({ timeout: 20_000 });
  await expect(page.locator('#search-status')).toContainText('找到');
  await page.getByRole('searchbox').press('ArrowDown');
  await expect(page.locator('#search-results a').first()).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.locator('article')).toBeVisible();
  expect(errors).toEqual([]);
});

test('theme, font and reading position survive navigation', async ({ page }) => {
  await page.goto('./cases/07/');
  await page.getByRole('button', { name: /切换.*模式/ }).click();
  const theme = await page.locator('html').getAttribute('data-theme');
  await page.getByRole('button', { name: '增大正文字号' }).click();
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', theme!);
  await expect(page.locator('[data-font-label]')).toHaveText('19');
  await page.locator('.prose h2').nth(3).scrollIntoViewIfNeeded();
  await expect.poll(() => page.evaluate(() => JSON.parse(localStorage.getItem('qwen-reader-positions-v1') || '{}')['cases/07']?.scroll || 0)).toBeGreaterThan(300);
  const before = await page.evaluate(() => scrollY);
  // Click the visible sticky header as a reader would; locator auto-scroll can
  // move the document before navigation and replace the intended saved point.
  const brand = await page.locator('.brand').boundingBox();
  expect(brand).not.toBeNull();
  await page.mouse.click(brand!.x + brand!.width / 2, brand!.y + brand!.height / 2);
  await expect(page.locator('#continue-reading')).toBeVisible();
  await expect(page.locator('[data-continue-title]')).toContainText('Doodle-in');
  await page.locator('#continue-reading').click();
  await expect.poll(() => page.evaluate(() => scrollY)).toBeGreaterThan(before * .8);
});

test('document code links open actual pinned source and allow file search', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('./code/map/');
  await page.locator('.prose').getByRole('link', { name: '2.1 LoRA 配置', exact: true }).click();
  await expect(page.locator('#source-title')).toHaveText('qwen_image_2_1_lora.yaml');
  await expect(page.locator('#source-lines')).toContainText('train_type: lora');
  await expect(page.locator('#source-revision')).toContainText('ec8e9e540df');
  await page.getByRole('searchbox', { name: '查找源文件' }).fill('image_dataset.py');
  await page.locator('#file-list a').first().click();
  await expect(page.locator('#source-title')).toHaveText('image_dataset.py');
  await expect(page.locator('#source-lines')).toContainText('class ImageDataset');
  await page.locator('#L20 > a').click();
  await expect(page).toHaveURL(/#L20$/);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
  expect(errors).toEqual([]);
});
