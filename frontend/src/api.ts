// The only module that talks to the backend. Components call these functions
// and get either a typed result or an ApiError with a message fit to show.

import { clientId } from './clientId'
import type { AnalyzeResponse, AskResponse, Health, ScanDetail, ScanPage, ScanSummary } from './types'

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
  if (response.status === 429) {
    const wait = response.headers.get('Retry-After')
    return `Too many requests in a short time. Please wait ${wait ?? 'a few'} seconds and try again.`
  }
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') return body.detail
    if (Array.isArray(body.detail) && body.detail.length > 0) return body.detail[0].msg
  } catch {
    // not JSON: fall through to the generic message
  }
  return `The service returned an error (${response.status}).`
}

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = TIMEOUT_MS): Promise<T> {
  // AbortController lets us give up on a request that hangs (a dead server, a
  // phone that lost signal) instead of spinning forever.
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  const headers = new Headers(init.headers)
  headers.set('X-Client-Id', clientId()) // results are saved to this browser's history
  let response: Response
  try {
    response = await fetch(path, { ...init, headers, signal: controller.signal })
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError('The request took too long. Please try again.')
    }
    throw new ApiError('Cannot reach the LabelLens service. Check your connection and try again.')
  } finally {
    clearTimeout(timer)
  }
  if (!response.ok) throw new ApiError(await errorMessage(response), response.status)
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

const json = (body: unknown): RequestInit => ({
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export function analyzeText(text: string): Promise<AnalyzeResponse> {
  return request('/analyze', { method: 'POST', ...json({ text }) })
}

export function scanImage(image: Blob, filename: string): Promise<AnalyzeResponse> {
  const form = new FormData()
  form.append('image', image, filename)
  // No Content-Type header: the browser sets multipart/form-data with the boundary itself.
  return request('/scan', { method: 'POST', body: form })
}

// --- scan history ---------------------------------------------------------------

export function listScans(limit = 20, offset = 0): Promise<ScanPage> {
  return request(`/scans?limit=${limit}&offset=${offset}`)
}

export function getScan(id: string): Promise<ScanDetail> {
  return request(`/scans/${encodeURIComponent(id)}`)
}

export function renameScan(id: string, name: string | null): Promise<ScanSummary> {
  return request(`/scans/${encodeURIComponent(id)}`, { method: 'PATCH', ...json({ name }) })
}

export function deleteScan(id: string): Promise<void> {
  return request(`/scans/${encodeURIComponent(id)}`, { method: 'DELETE' })
}

// --- ask about this label -----------------------------------------------------------

export function getHealth(): Promise<Health> {
  return request('/health', {}, 10_000)
}

export function askAboutScan(id: string, question: string): Promise<AskResponse> {
  // The local LLM can take tens of seconds when it has to load first.
  return request(`/scans/${encodeURIComponent(id)}/ask`, { method: 'POST', ...json({ question }) }, 120_000)
}
