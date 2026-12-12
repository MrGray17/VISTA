import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './e2e',
  timeout: 180_000,
  workers: 1,
  outputDir: '../data/reports/browser/test-results',
  reporter: [['list'], ['html', { outputFolder: '../data/reports/browser/html', open: 'never' }]],
  use: {
    baseURL: process.env.VISTA_BASE_URL ?? 'http://127.0.0.1:8082',
    channel: process.env.VISTA_BROWSER_CHANNEL ?? (process.platform === 'win32' ? 'msedge' : 'chrome'),
    headless: true,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    reducedMotion: 'reduce',
  },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 960 } } },
    { name: 'mobile', use: { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true } },
  ],
})
