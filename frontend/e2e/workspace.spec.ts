import { test, expect } from '@playwright/test'
import { mkdir, writeFile } from 'node:fs/promises'
import path from 'node:path'
import AxeBuilder from '@axe-core/playwright'
import type { Result } from 'axe-core'

const routes = [
  ['overview', 'Overview'], ['videos', 'Video library'], ['incidents', 'Incident review'],
  ['compare', 'Compare video'], ['experiments', 'Experiments'], ['models', 'Models'],
  ['analytics', 'Analytics'], ['settings', 'Settings'],
] as const

test('the home workflow leads directly to upload, analysis and review', async ({ page }) => {
  await page.goto('/#overview')
  const workflow = page.getByRole('region', { name: 'Analyze a video' })
  await expect(workflow).toBeVisible()
  const chooser = page.waitForEvent('filechooser')
  await workflow.getByRole('button', { name: 'Upload video' }).click()
  expect((await chooser).isMultiple()).toBe(false)
  await workflow.getByRole('button', { name: 'Open video library' }).click()
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Video library')
  const footage = page.locator('.videoRow').first()
  await expect(footage).toBeVisible()
  await footage.click()
  await expect(page.getByRole('button', { name: 'Run analysis', exact: true })).toBeVisible()
  await expect(page.getByLabel('Score threshold')).toBeHidden()
  await page.getByText('Analysis settings', { exact: true }).click()
  await expect(page.getByLabel('Score threshold')).toBeVisible()
  await page.getByRole('navigation').getByRole('button', { name: 'Overview' }).click()
  await workflow.getByRole('button', { name: 'Review incidents' }).click()
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Incident review')
})

test('comparison keeps the chosen footage while filtering the library', async ({ page }) => {
  await page.goto('/#compare')
  const select = page.getByRole('combobox', { name: 'Video', exact: true })
  await expect(select.locator('option').nth(1)).toBeAttached()
  const video = await select.locator('option').nth(1).getAttribute('value')
  expect(video).toBeTruthy()
  await select.selectOption(video!)
  const searched = page.waitForResponse(response =>
    new URL(response.url()).searchParams.get('search') === 'no-such-vista-release-fixture')
  await page.getByLabel('Find footage').fill('no-such-vista-release-fixture')
  expect((await (await searched).json()).total).toBe(0)
  await expect(select.locator('option')).toHaveCount(2)
  await expect(select).toHaveValue(video!)
  await expect(page.locator('video.comparisonPlayer')).toHaveAttribute('src', `/api/v1/videos/${video}/content`)
})

test('all workspace pages render in both themes without page overflow or runtime errors', async ({ page }, testInfo) => {
  const errors: string[] = []
  const accessibility: { route: string; theme: string; violations: Result[] }[] = []
  page.on('pageerror', error => errors.push(error.message))
  const directory = path.resolve('../data/reports/browser', testInfo.project.name)
  await mkdir(directory, { recursive: true })
  await page.goto('/#overview')
  await expect(page.locator('.app')).toBeVisible()
  for (const theme of ['light', 'dark']) {
    const isLight = await page.locator('.app').evaluate(node => node.classList.contains('light'))
    if (isLight !== (theme === 'light')) {
      await page.getByRole('button', { name: `Switch to ${theme} theme` }).click()
    }
    if (theme === 'light') await expect(page.locator('.app')).toHaveClass(/light/)
    else await expect(page.locator('.app')).not.toHaveClass(/light/)
    for (const [route, title] of routes) {
      await page.goto(`/#${route}`)
      await expect(page.getByRole('heading', { level: 1 })).toHaveText(title)
      await page.waitForLoadState('networkidle')
      await expect(page.locator('main .empty').filter({ hasText: /^Loading /i })).toHaveCount(0)
      if (route === 'experiments') await expect(page.getByText('Experiment ledger', { exact: true })).toBeVisible()
      await page.evaluate(() => document.fonts.ready)
      const viewportWidth = page.viewportSize()!.width
      await expect.poll(() => page.evaluate(width => document.documentElement.scrollWidth - width, viewportWidth), { message: `${route}/${theme}: viewport overflow` }).toBeLessThanOrEqual(1)
      await page.screenshot({ path: path.join(directory, `${route}-${theme}.png`), fullPage: true })
      const audit = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze()
      accessibility.push({ route, theme, violations: audit.violations })
    }
  }
  await writeFile(path.join(directory, 'runtime-errors.json'), JSON.stringify(errors, null, 2))
  await writeFile(path.join(directory, 'accessibility.json'), JSON.stringify(accessibility, null, 2))
  expect(errors).toEqual([])
  const violations = accessibility.flatMap(audit => audit.violations.map(issue => ({
    route: audit.route, theme: audit.theme, rule: issue.id,
    targets: issue.nodes.map(node => node.target),
  })))
  expect(violations).toEqual([])
})

test('navigation, real footage, search, inspector and review dialog work without saving a review', async ({ page }) => {
  await page.goto('/#overview')
  const nav = page.getByRole('navigation', { name: 'Main navigation' })
  await nav.getByRole('button', { name: 'Video library', exact: true }).click()
  await expect(page).toHaveURL(/#videos$/)
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Video library')
  const search = page.getByRole('textbox', { name: 'Search video library' })
  if (await search.count()) {
    await search.fill('demo-rwf2000-transfer')
    await expect(page.locator('.libraryList')).toContainText('demo-rwf2000-transfer')
    await expect.poll(async () => { const rows = await page.locator('.videoRow').allTextContents(); return rows.length > 0 && rows.every(text => text.includes('demo-rwf2000-transfer')) }).toBe(true)
    await search.fill('')
  }
  await page.goto('/#overview')
  const footage = page.locator('.footageCard').first()
  test.skip(await footage.count() === 0, 'No recorded footage in this workspace')
  await footage.click()
  await expect(page).toHaveURL(/#videos$/)
  const player = page.locator('video[controls]')
  await expect(player).toBeVisible()
  await expect.poll(() => player.evaluate(video => (video as HTMLVideoElement).readyState)).toBeGreaterThanOrEqual(2)
  await player.evaluate(async video => { const element = video as HTMLVideoElement; element.muted = true; await element.play() })
  await expect.poll(() => player.evaluate(video => (video as HTMLVideoElement).currentTime)).toBeGreaterThan(0)
  await player.evaluate(video => (video as HTMLVideoElement).pause())
  await page.goto('/#incidents')
  const history = page.getByRole('button', { name: 'History', exact: true }).first()
  if (await history.count()) {
    await history.click()
    const dialog = page.getByRole('dialog', { name: 'Incident review' })
    await expect(dialog).toBeVisible()
    await expect(dialog.getByLabel('Decision', { exact: true })).toBeVisible()
    const dialogAudit = await new AxeBuilder({ page }).include('dialog').withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze()
    expect(dialogAudit.violations.map(issue => issue.id)).toEqual([])
    await dialog.getByRole('button', { name: 'Cancel', exact: true }).click()
    await expect(dialog).not.toBeVisible()
    await history.click()
    await expect(dialog).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(dialog).not.toBeVisible()
  }
})
