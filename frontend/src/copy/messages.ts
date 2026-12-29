import type { ApiError } from '../api/client'
import type { Failure, Insights, Progress } from '../api/types'

/** What people read when something goes wrong: a light title, then the facts and the way out. */
export type Message = { title: string; body: string }

export function waitTime(seconds: number | null): string {
  if (!seconds) return 'in a moment'
  if (seconds < 90) return `in ${seconds} seconds`
  if (seconds < 5400) return `in ${Math.ceil(seconds / 60)} minutes`
  return `in ${Math.ceil(seconds / 3600)} hours`
}

const COMMON: Record<string, (error: ApiError) => Message> = {
  network: () => ({
    title: 'We lost the line',
    body: 'The server did not answer. Check your connection and try again. Your file is still here.',
  }),
  internal_error: () => ({
    title: 'This incident is ours',
    body: 'Something failed on the server, not in your file. Try again in a moment.',
  }),
  rate_limited: (error) => ({
    title: 'Even sirens need to cool down',
    body: `That was a lot of requests in a short time. Try again ${waitTime(error.retryAfter)}.`,
  }),
}

const UPLOAD: Record<string, (error: ApiError) => Message> = {
  unsupported_format: () => ({
    title: 'That file speaks another language',
    body: 'Blip reads CSV, XLSX and XLS. Export the incidents in one of those formats and drop the file here.',
  }),
  missing_columns: (error) => ({
    title:
      error.columns.length === 1
        ? 'One column called in sick'
        : `${error.columns.length || 'Some'} columns called in sick`,
    body: 'The analysis needs the columns below. Add them to the export, in any order, and upload it again.',
  }),
  empty_file: () => ({
    title: 'Zero incidents. Congratulations?',
    body: 'The file has no rows to analyze. If that is not good news, check the filter of your export and upload it again.',
  }),
  unreadable_file: () => ({
    title: 'This spreadsheet arrived scrambled',
    body: 'The extension says spreadsheet, but the content disagrees. Open it, save a new copy as CSV or XLSX and upload that one.',
  }),
  invalid_values: () => ({
    title: 'Some cells went off script',
    body: 'The columns are right, but some values cannot be scored. Check service, priority and state, then upload it again.',
  }),
  file_too_large: () => ({
    title: 'That is one heavy backlog',
    body: 'Files can be up to 10 MB. Filter the export by date or service and upload the lighter version.',
  }),
}

const AI: Record<string, (error: ApiError) => Message> = {
  daily_limit: (error) => ({
    title: 'The AI has clocked out for today',
    body: `This public demo reached its daily number of AI analyses. It starts again ${waitTime(error.retryAfter)}. Everything above keeps working.`,
  }),
  server_busy: (error) => ({
    title: 'There is a queue at the AI desk',
    body: `Several analyses are running at once. Try again ${waitTime(error.retryAfter)}.`,
  }),
}

export function uploadMessage(error: ApiError): Message {
  return (UPLOAD[error.code] ?? COMMON[error.code] ?? COMMON.internal_error!)(error)
}

export function aiErrorMessage(error: ApiError): Message {
  return (AI[error.code] ?? UPLOAD[error.code] ?? COMMON[error.code] ?? COMMON.internal_error!)(
    error,
  )
}

const GEMINI_TITLES: Record<string, string> = {
  quota: 'Gemini has used up its quota',
  availability: 'Gemini is having an incident of its own',
  auth_or_permissions: 'Gemini did not recognize our badge',
  not_configured: 'Nobody gave Gemini its badge',
  response_parse: 'Gemini answered in riddles',
}

const REASONS: Record<string, string> = {
  quota: 'quota limit reached',
  availability: 'service overloaded or too slow',
  auth_or_permissions: 'access key missing or rejected',
  not_configured: 'no access key configured',
  response_parse: 'the answer had an unusable format',
  request: 'the request was rejected',
  provider_access_denied: 'the provider denied access',
  model_not_supported: 'the model is not supported',
  model_or_endpoint_not_found: 'the model was not found',
  empty_response: 'the answer was empty',
  response_or_network: 'network problem or unusable answer',
}

const NAMES = { gemini: 'Gemini', hugging_face: 'Hugging Face' }

export function failureLine(failure: Failure): string {
  return `${NAMES[failure.provider]}: ${REASONS[failure.reason] ?? 'it could not finish the analysis'}`
}

/** Shown next to the result when a backup did the work. */
export function sourceMessage(insights: Insights): Message | null {
  if (insights.source === 'gemini') return null
  if (insights.source === 'hugging_face') {
    const reason = insights.failures[0]?.reason ?? ''
    return {
      title: GEMINI_TITLES[reason] ?? 'Gemini could not finish the analysis',
      body: 'Hugging Face picked up the pager and wrote this analysis instead.',
    }
  }
  return {
    title: 'Both AIs are off duty',
    body: 'The available AI providers could not complete the analysis, so the built-in rules did. Less poetry, same solid numbers.',
  }
}

export function progressMessage(progress: Progress | null): string {
  switch (progress?.stage) {
    case 'hugging_face':
      return `${GEMINI_TITLES[progress.reason ?? ''] ?? 'Gemini could not finish'}. Hugging Face is taking over.`
    case 'backend_fallback':
      return 'Both AIs are off duty. The built-in rules are writing the brief.'
    default:
      return 'Gemini is reading your incidents.'
  }
}

export const WAITING_LINES = [
  'Separating root causes from rumours.',
  'Asking the tickets what really happened.',
  'Checking who owns what before anyone asks.',
  'Turning stack traces into sentences.',
  'Drafting emails that people may finish reading.',
]
