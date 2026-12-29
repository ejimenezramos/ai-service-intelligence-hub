import type { Page } from '@playwright/test'

const list = (word: string) => [`${word} one`, `${word} two`, `${word} three`]

/** Answer as if a provider had written the analysis. */
export async function mockInsights(page: Page, source: string, failures: object[] = []) {
  const link = 'https://example.com/?a=1&b=2'
  const insights = {
    source,
    brief_title:
      source === 'gemini' ? 'AI Decision Brief - Gemini' : 'AI Decision Brief - Hugging Face',
    failures,
    decision: {
      executive_summary: 'Checkout is slow and it matters.',
      stakeholder_message: 'We are on it.',
      key_patterns: list('Pattern'),
      backlog_priorities: list('Priority'),
      probable_root_causes: list('Cause'),
      leadership_actions: list('Action'),
    },
    emails: [1, 2].map((n) => ({
      audience: `Audience ${n}`,
      subject: `Subject ${n}`,
      content: 'Hi,\n\nThis is the draft.',
      stakeholder_summary: 'Customer Support +2 more',
      impact_summary: 'High impact',
      gmail_link: link,
      outlook_link: link,
      mailto_link: 'mailto:a@example.com',
    })),
    calls: [1, 2].map((n) => ({
      title: `Call ${n}`,
      purpose: 'Agree on the next step',
      stakeholder_summary: 'Service Manager',
      calendar_link: link,
      outlook_calendar_link: link,
      ics_link: 'data:text/calendar;charset=utf-8,BEGIN%3AVCALENDAR',
      ics_filename: 'call.ics',
    })),
  }
  await page.route('**/api/incidents/insights', (route) =>
    route.fulfill({
      contentType: 'application/x-ndjson',
      body: `{"event":"progress","stage":"gemini"}\n${JSON.stringify({ event: 'result', insights })}\n`,
    }),
  )
}

export async function openDemo(page: Page, name = 'Retail / E-commerce') {
  await page.getByRole('button', { name: `Open ${name}` }).click()
  await page.getByRole('heading', { name: 'Operational overview' }).waitFor()
}
