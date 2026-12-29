import { readFile } from 'node:fs/promises'
import { expect, test } from '@playwright/test'
import { mockInsights, openDemo } from './helpers'

const DATA = '../backend/data'
const DATASETS = [
  {
    name: 'Retail / E-commerce',
    file: 'sample_incidents_org1.csv',
    figures: [12, 3, 8, 9, 8, 2],
    service: 'Checkout Platform',
  },
  {
    name: 'Healthcare / Hospital',
    file: 'sample_incidents_org2.xlsx',
    figures: [12, 4, 10, 11, 9, 5],
    service: 'Electronic Health Record',
  },
  {
    name: 'B2B SaaS Platform',
    file: 'sample_incidents_org3.csv',
    figures: [12, 4, 9, 11, 10, 2],
    service: 'Public API Gateway',
  },
]

for (const { name, file, figures, service } of DATASETS) {
  test(`${name}: from the uploaded file to the decision brief`, async ({ page }) => {
    await page.goto('/')
    await page.locator('input[type=file]').setInputFiles(`${DATA}/${file}`)

    const overview = page.locator('#overview')
    await expect(overview).toBeInViewport()
    await expect(overview.locator('dd .sr-only')).toHaveText(figures.map(String))
    await expect(overview.getByText('Most impacted service').locator('..')).toContainText(service)
    await expect(overview.getByRole('row')).toHaveCount(13)

    await expect(page.getByRole('tabpanel').getByRole('row').nth(1)).toContainText(
      service === 'Public API Gateway' ? 'Kubernetes Platform' : service,
    )
    await page.getByRole('tab', { name: 'Backlog priorities' }).click()
    await expect(
      page.getByRole('region', { name: 'Backlog priorities' }).getByRole('row'),
    ).toHaveCount(13)
    await page.getByRole('tab', { name: 'Visual insights' }).click()
    await expect(page.locator('.chart')).toHaveCount(4)
    await page.getByRole('tab', { name: 'Leadership support' }).click()
    await expect(page.getByText('Team coordination')).toBeVisible()

    await page.getByRole('button', { name: 'Generate insights' }).click()
    await expect(page.locator('#communications')).toBeInViewport()
    await expect(page.getByText('Both AIs are off duty')).toBeVisible()
    await expect(page.locator('#communications article')).toHaveCount(4)
    await expect(page.getByRole('heading', { name: 'Back Decision Brief' })).toBeAttached()
    await expect(page.locator('#brief .brief-list')).toHaveCount(4)
  })
}

test('the sample files can be downloaded', async ({ page }) => {
  await page.goto('/')
  for (const { name, file } of DATASETS) {
    const download = page.waitForEvent('download')
    await page.getByRole('link', { name: `Download ${name}` }).click()
    const saved = await download
    expect(saved.suggestedFilename()).toBe(file)
    expect(await readFile(await saved.path())).toEqual(await readFile(`${DATA}/${file}`))
  }
})

test('a dropped file is analyzed', async ({ page }) => {
  await page.goto('/')
  const text = await readFile(`${DATA}/sample_incidents_org1.csv`, 'utf8')
  const transfer = await page.evaluateHandle((content) => {
    const data = new DataTransfer()
    data.items.add(new File([content], 'dropped.csv', { type: 'text/csv' }))
    return data
  }, text)
  await page.locator('.dropzone').dispatchEvent('drop', { dataTransfer: transfer })
  await expect(page.getByRole('heading', { name: 'Operational overview' })).toBeVisible()
  await expect(page.locator('.dropzone')).toContainText('dropped.csv')
})

test('email and calendar drafts open where they should', async ({ page, context }) => {
  await context.route(/google\.com|office\.com|live\.com/, (route) => route.fulfill({ body: 'ok' }))
  await page.goto('/')
  await openDemo(page)
  await page.getByRole('button', { name: 'Generate insights' }).click()
  const drafts = page.locator('#communications article')
  const email = drafts.nth(0)
  const call = drafts.nth(2)

  await email.getByText('Read the draft').click()
  await expect(email.getByText('Why this matters')).toBeVisible()
  await expect(email.getByRole('link', { name: 'Gmail' })).toHaveAttribute(
    'href',
    /^https:\/\/mail\.google\.com\/mail\/\?view=cm/,
  )
  await expect(email.getByRole('link', { name: 'Outlook' })).toHaveAttribute(
    'href',
    /^https:\/\/outlook\.live\.com\/mail/,
  )
  await expect(call.getByRole('link', { name: 'Google Calendar' })).toHaveAttribute(
    'href',
    /^https:\/\/calendar\.google\.com/,
  )

  const download = page.waitForEvent('download')
  const popup = page.waitForEvent('popup')
  await call.getByRole('button', { name: 'Outlook / Teams' }).click()
  expect((await download).suggestedFilename()).toMatch(/\.ics$/)
  await (await popup).waitForURL(/^https:\/\/outlook\.office\.com\/calendar/)

  await page.setViewportSize({ width: 390, height: 844 })
  await expect(email.getByRole('link', { name: 'Mail app' })).toHaveAttribute('href', /^mailto:/)
})

test('names the provider that wrote the analysis', async ({ page }) => {
  await page.goto('/')
  await openDemo(page)
  await mockInsights(page, 'gemini')
  await page.getByRole('button', { name: 'Generate insights' }).click()
  await expect(page.getByRole('heading', { name: 'AI Decision Brief - Gemini' })).toBeAttached()
  await expect(page.locator('#communications .notice')).toHaveCount(0)

  await page.unrouteAll()
  await mockInsights(page, 'hugging_face', [{ provider: 'gemini', reason: 'quota' }])
  await page.getByRole('button', { name: 'Generate again' }).click()
  await expect(page.getByText('Gemini has used up its quota')).toBeVisible()
  await expect(
    page.getByRole('heading', { name: 'AI Decision Brief - Hugging Face' }),
  ).toBeAttached()
})

test('a bad file explains itself and clears old results; a good one recovers', async ({ page }) => {
  await page.goto('/')
  await openDemo(page)
  const input = page.locator('input[type=file]')
  await input.setInputFiles({
    name: 'a.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('incident_id,priority\n1,High\n'),
  })
  await expect(page.getByRole('alert')).toContainText('8 columns called in sick')
  await expect(page.getByRole('alert')).toContainText('business_impact')
  await expect(page.getByRole('alert')).toBeInViewport()
  await expect(page.locator('#overview')).toHaveCount(0)
  await openDemo(page)
  await expect(page.getByRole('alert')).toHaveCount(0)
})

test('AI limits and lost connections keep the rest of the page working', async ({ page }) => {
  await page.goto('/')
  await openDemo(page)
  await page.route('**/api/incidents/insights', (route) =>
    route.fulfill({
      status: 429,
      json: { error: { code: 'daily_limit', message: '', retry_after_seconds: 7200 } },
    }),
  )
  await page.getByRole('button', { name: 'Generate insights' }).click()
  await expect(page.getByRole('alert')).toContainText('The AI has clocked out for today')
  await page.unrouteAll()
  await page.route('**/api/incidents/insights', (route) => route.abort())
  await page.getByRole('button', { name: 'Generate insights' }).click()
  await expect(page.getByRole('alert')).toContainText('We lost the line')
  await expect(page.locator('#overview')).toBeAttached()
})

test('light by default; the choice is remembered', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' })
  await page.goto('/')
  const html = page.locator('html')
  await expect(html).toHaveAttribute('data-theme', 'light')
  await page.getByRole('button', { name: 'Switch to dark mode' }).click()
  await expect(html).toHaveAttribute('data-theme', 'dark')
  await page.reload()
  await expect(html).toHaveAttribute('data-theme', 'dark')
})

test('the overview leads to the AI analysis and then to its results', async ({ page }) => {
  await page.goto('/')
  await openDemo(page)
  await mockInsights(page, 'gemini')
  await page.getByRole('button', { name: 'Go to AI analysis' }).click()
  const generate = page.getByRole('button', { name: 'Generate insights' })
  await expect(generate).toBeFocused()
  await expect(generate).toBeInViewport({ ratio: 1 })
  await generate.click()
  await expect(page.locator('#communications')).toBeInViewport()
  await page.getByRole('link', { name: 'Overview' }).click()
  await page.getByRole('button', { name: 'Go to the drafts' }).click()
  await expect(page.getByRole('heading', { name: 'Communication assistant' })).toBeFocused()
})
