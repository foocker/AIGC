import { defineConfig, devices } from '@playwright/test';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';

const base = (process.env.BASE_PATH || '/').replace(/\/?$/, '/');
const astro = JSON.parse(readFileSync('node_modules/astro/package.json', 'utf8'));
const bin = typeof astro.bin === 'string' ? astro.bin : astro.bin.astro;
const browser = process.env.CHROME_PATH || [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
].find(existsSync);
export default defineConfig({
  testDir: './tests',
  fullyParallel: true,
  workers: 2,
  timeout: 45_000,
  use: {
    baseURL: `http://127.0.0.1:4322${base}`,
    trace: 'retain-on-failure',
    ...(browser ? { launchOptions: { executablePath: browser } } : {}),
  },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 1000 } } },
    { name: 'mobile', use: { ...devices['iPhone 13'], defaultBrowserType: 'chromium' } },
  ],
  webServer: {
    command: `"${process.execPath}" "${path.join('node_modules/astro', bin)}" preview --host 127.0.0.1 --port 4322`,
    url: `http://127.0.0.1:4322${base}`,
    reuseExistingServer: !process.env.CI,
    timeout: 30_000,
  },
});
