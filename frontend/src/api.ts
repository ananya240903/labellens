// The only module that talks to the backend. Components call these functions
// and get either a typed result or an ApiError with a message fit to show.

import type { AnalyzeResponse } from './types'

const TIMEOUT_MS = 60_000 // a first scan after the server starts can take several seconds

export class ApiError extends Error {
  readonly status: number | null

  constructor(message: string, status: number | null = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

/** FastAPI errors are {"detail": "..."} or, for validation, {"detail": [{"msg": "..."}]}. */
async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') return body.detail
    if (Array.isArray(body.detail) && body.detail.length > 0) return body.detail[0].msg
  } catch {
    // not JSON: fall through to the generic message
  }
  return `The service returned an error (${response.status}).`
}

async function post(path: string, init: RequestInit, timeoutMs = TIMEOUT_MS): Promise<AnalyzeResponse> {
  // AbortController lets us give up on a request that hangs (a dead server, a
  // phone that lost signal) instead of spinning forever.
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  let response: Response
  try {
    response = await fetch(path, { method: 'POST', ...init, signal: controller.signal })
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError('The request took too long. Please try again.')
    }
    throw new ApiError('Cannot reach the LabelLens service. Check your connection and try again.')
  } finally {
    clearTimeout(timer)
  }
  if (!response.ok) throw new ApiError(await errorMessage(response), response.status)
  return (await response.json()) as AnalyzeResponse
}

export function analyzeText(text: string): Promise<AnalyzeResponse> {
  return post('/analyze', {
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  })
}

export function scanImage(image: Blob, filename: string): Promise<AnalyzeResponse> {
  const form = new FormData()
  form.append('image', image, filename)
  // No Content-Type header: the browser sets multipart/form-data with the boundary itself.
  return post('/scan', { body: form })
}
