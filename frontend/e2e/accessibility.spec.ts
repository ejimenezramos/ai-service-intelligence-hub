import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page } from '@playwright/test'
import { openDemo } from './helpers'

const TAGS = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']

async function check(page: Page, state: string) {
  // Colours are only meaningful once the entrance animations have finished.
  await page.evaluate(() =>
    Promise.allSettled(
      document
        .getAnimations()
        .filter((animation) => animation.effect?.getComputedTiming().iterations !== Infinity)
        .map((animation) => animation.finished),
    ),
  )
  // From the top, so the fixed header does not cover a control halfway.
  await page.evaluate(() => scrollTo({ top: 0, behavior: 'instant' }))
  await page.waitForTimeout(400)
  const { violations } = await new AxeBuilder({ page }).withTags(TAGS).analyze()
  expect(
    violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target).join(' | ')}`),
    state,
  ).toEqual([])
  const extra = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
  expect(extra, `${state}: no sideways scrolling`).toBeLessThanOrEqual(0)
}

for (const theme of ['light', 'dark']) {
  for (const width of [1440, 820, 390, 320]) {
    test(`${theme} at ${width}px`, async ({ page }) => {
      test.setTimeout(90_000)
      await page.addInitScript((value) => localStorage.setItem('aisi-theme', value), theme)
      await page.setViewportSize({ width, height: 900 })
      await page.goto('/')
      await page.waitForTimeout(1500)
      await check(page, 'start')
      await page.locator('input[type=file]').setInputFiles({
        name: 'a.csv',
        mimeType: 'text/csv',
        buffer: Buffer.from('incident_id\n1\n'),
      })
      await page.getByRole('alert').waitFor()
      await check(page, 'file error')
      await openDemo(page)
      for (const tab of [
        'Patterns',
        'Backlog priorities',
        'Visual insights',
        'Leadership support',
      ]) {
        await page.getByRole('tab', { name: tab }).click()
        await check(page, tab)
      }
      await page.getByRole('button', { name: 'Generate insights' }).click()
      await page.getByText('Both AIs are off duty').waitFor()
      await check(page, 'results')
    })
  }
}

test('tabs work with the keyboard and results take the focus', async ({ page }) => {
  await page.goto('/')
  await openDemo(page)
  await expect(page.getByRole('heading', { name: 'Operational overview' })).toBeFocused()
  await page.getByRole('tab', { name: 'Patterns' }).focus()
  await page.keyboard.press('ArrowLeft')
  await expect(page.getByRole('tab', { name: 'Leadership support' })).toBeFocused()
  await expect(page.getByRole('tabpanel')).toContainText('Team coordination')
})

test('without motion, nothing moves', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/')
  await page.waitForTimeout(300)
  expect(await page.evaluate(() => document.getAnimations().length)).toBe(0)
})
