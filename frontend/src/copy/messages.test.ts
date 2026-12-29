import { expect, test } from 'vitest'
import { ApiError } from '../api/client'
import type { Insights } from '../api/types'
import { aiErrorMessage, progressMessage, sourceMessage, uploadMessage, waitTime } from './messages'

const insights = (source: Insights['source'], reason = 'quota') =>
  ({ source, failures: [{ provider: 'gemini', reason }] }) as Insights

test('every file problem the API can report has its own message', () => {
  const codes = [
    'unsupported_format',
    'missing_columns',
    'empty_file',
    'unreadable_file',
    'invalid_values',
    'file_too_large',
    'rate_limited',
    'network',
    'internal_error',
  ]
  const titles = codes.map((code) => uploadMessage(new ApiError(code)).title)
  expect(new Set(titles).size).toBe(codes.length)
})

test('an unknown code still explains what to do', () => {
  expect(uploadMessage(new ApiError('surprise')).title).toBe('This incident is ours')
  expect(aiErrorMessage(new ApiError('surprise')).title).toBe('This incident is ours')
})

test('counts the missing columns', () => {
  expect(uploadMessage(new ApiError('missing_columns', '', ['state'])).title).toMatch(/^One column/)
  expect(uploadMessage(new ApiError('missing_columns', '', ['a', 'b'])).title).toMatch(/^2 columns/)
})

test('says who wrote the analysis and why', () => {
  expect(sourceMessage(insights('gemini'))).toBeNull()
  expect(sourceMessage(insights('hugging_face'))?.title).toBe('Gemini has used up its quota')
  expect(sourceMessage(insights('hugging_face', 'other'))?.title).toMatch(/could not finish/)
  expect(sourceMessage(insights('backend_fallback'))?.body).toMatch(/built-in rules/)
})

test('progress follows the provider chain', () => {
  expect(progressMessage(null)).toMatch(/^Gemini is reading/)
  expect(progressMessage({ stage: 'hugging_face', reason: 'availability' })).toMatch(
    /Hugging Face is taking over/,
  )
  expect(progressMessage({ stage: 'backend_fallback' })).toMatch(/built-in rules/)
})

test('waiting times are easy to read', () => {
  expect([null, 30, 600, 20000].map(waitTime)).toEqual([
    'in a moment',
    'in 30 seconds',
    'in 10 minutes',
    'in 6 hours',
  ])
})
