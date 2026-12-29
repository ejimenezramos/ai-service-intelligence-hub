import { afterEach, expect, test, vi } from 'vitest'
import { ApiError, getInsights, getOverview } from './client'

const file = new File(['x'], 'a.csv')
const signal = new AbortController().signal
afterEach(() => vi.unstubAllGlobals())

function answer(chunks: string[], init?: ResponseInit) {
  const encoder = new TextEncoder()
  const body = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk))
      controller.close()
    },
  })
  vi.stubGlobal('fetch', async () => new Response(body, init))
}

test('reads progress and the result even when lines arrive in pieces', async () => {
  answer([
    '{"event":"progress","stage":"gemini"}\n{"event":"prog',
    'ress","stage":"hugging_face","reason":"quota"}\n{"event":"heartbeat"}\n',
    '{"event":"result","insights":{"source":"hugging_face"}}\n',
  ])
  const progress = vi.fn()
  const result = await getInsights(file, signal, progress)
  expect(result.source).toBe('hugging_face')
  expect(progress.mock.calls.map(([event]) => event.stage)).toEqual(['gemini', 'hugging_face'])
})

test.each([
  [
    'the server reports a failure',
    ['{"event":"error","code":"internal_error"}\n'],
    'internal_error',
  ],
  ['the connection closes early', ['{"event":"progress","stage":"gemini"}\n'], 'network'],
])('fails clearly when %s', async (_, chunks, code) => {
  answer(chunks)
  await expect(getInsights(file, signal, () => {})).rejects.toMatchObject({ code })
})

test('keeps the code, the columns and the waiting time of an API error', async () => {
  answer(['{"error":{"code":"missing_columns","message":"m","columns":["state"]}}'], {
    status: 422,
  })
  const error = await getOverview(file, signal).catch((problem) => problem)
  expect(error).toBeInstanceOf(ApiError)
  expect(error).toMatchObject({ code: 'missing_columns', columns: ['state'], retryAfter: null })
})

test('a proxy error page and a lost connection also become API errors', async () => {
  answer(['<h1>Bad gateway</h1>'], { status: 502 })
  await expect(getOverview(file, signal)).rejects.toMatchObject({ code: 'internal_error' })
  vi.stubGlobal('fetch', async () => {
    throw new TypeError('Failed to fetch')
  })
  await expect(getOverview(file, signal)).rejects.toMatchObject({ code: 'network' })
})
