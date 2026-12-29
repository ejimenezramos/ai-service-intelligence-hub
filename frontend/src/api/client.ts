import type { Demo, Insights, Overview, Progress } from './types'

export class ApiError extends Error {
  code: string
  columns: string[]
  retryAfter: number | null

  constructor(
    code: string,
    message = '',
    columns: string[] = [],
    retryAfter: number | null = null,
  ) {
    super(message)
    this.code = code
    this.columns = columns
    this.retryAfter = retryAfter
  }
}

async function request(url: string, init?: RequestInit): Promise<Response> {
  let response: Response
  try {
    response = await fetch(url, init)
  } catch (error) {
    if (init?.signal?.aborted) throw error
    throw new ApiError('network')
  }
  if (response.ok) return response
  const body = await response.json().catch(() => null)
  const detail = body?.error
  throw new ApiError(
    detail?.code ?? 'internal_error',
    detail?.message,
    detail?.columns,
    detail?.retry_after_seconds ?? null,
  )
}

function withFile(file: File, signal: AbortSignal): RequestInit {
  const body = new FormData()
  body.append('file', file, file.name)
  return { method: 'POST', body, signal }
}

export async function getOverview(file: File, signal: AbortSignal): Promise<Overview> {
  return (await request('/api/incidents/overview', withFile(file, signal))).json()
}

export async function getDemos(): Promise<Demo[]> {
  return (await request('/api/demos')).json()
}

export const demoUrl = (demo: Demo) => `/api/demos/${demo.id}/file`

export async function getDemoFile(demo: Demo): Promise<File> {
  const blob = await (await request(demoUrl(demo))).blob()
  return new File([blob], demo.file, { type: blob.type })
}

/** The server answers with one JSON document per line, as the analysis advances. */
export async function getInsights(
  file: File,
  signal: AbortSignal,
  onProgress: (progress: Progress) => void,
): Promise<Insights> {
  const response = await request('/api/incidents/insights', withFile(file, signal))
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader()
  let pending = ''
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      const lines = (pending + value).split('\n')
      pending = lines.pop() ?? ''
      for (const line of lines) {
        if (!line) continue
        const message = JSON.parse(line)
        if (message.event === 'progress') onProgress(message)
        if (message.event === 'error') throw new ApiError(message.code)
        if (message.event === 'result') return message.insights
      }
    }
  } catch (error) {
    if (error instanceof ApiError || signal.aborted) throw error
    throw new ApiError('network')
  }
  throw new ApiError('network') // the connection closed before the result
}
