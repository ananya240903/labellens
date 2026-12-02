import { describe, expect, it, vi } from 'vitest'

import { analyzeText, ApiError, scanImage } from './api'
import { jsonResponse, okResult } from './test/fixtures'

describe('api client', () => {
  it('posts text as JSON and returns the parsed result', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(okResult()))
    vi.stubGlobal('fetch', fetchMock)
    const result = await analyzeText('sugar, salt')
    expect(result.nova?.group).toBe(4)
    const [path, init] = fetchMock.mock.calls[0]
    expect(path).toBe('/analyze')
    expect(JSON.parse(init.body)).toEqual({ text: 'sugar, salt' })
  })

  it('sends a photo as multipart form data', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(okResult()))
    vi.stubGlobal('fetch', fetchMock)
    await scanImage(new Blob(['x'], { type: 'image/jpeg' }), 'label.jpg')
    const [path, init] = fetchMock.mock.calls[0]
    expect(path).toBe('/scan')
    expect(init.body).toBeInstanceOf(FormData)
    expect((init.body as FormData).get('image')).toBeInstanceOf(Blob)
  })

  it("shows FastAPI's error message", async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse({ detail: 'the upload is not a readable image' }, 400)))
    await expect(scanImage(new Blob(['x']), 'x.txt')).rejects.toThrow('the upload is not a readable image')
  })

  it('reads validation errors', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse({ detail: [{ msg: 'Field required' }] }, 422)))
    await expect(analyzeText('')).rejects.toMatchObject({ message: 'Field required', status: 422 })
  })

  it('sends the same anonymous client id with every request', async () => {
    // A fresh Response per call: a response body can be read only once.
    const fetchMock = vi.fn(async (_path: string, _init: RequestInit) => jsonResponse(okResult()))
    vi.stubGlobal('fetch', fetchMock)
    await analyzeText('sugar')
    await analyzeText('salt')
    const ids = fetchMock.mock.calls.map(([, init]) => new Headers(init.headers).get('X-Client-Id'))
    expect(ids[0]).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/)
    expect(ids[1]).toBe(ids[0])
  })

  it('explains rate limiting with the wait time', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response('{"detail":"too many"}', { status: 429, headers: { 'Retry-After': '7' } })),
    )
    await expect(analyzeText('sugar')).rejects.toThrow('Please wait 7 seconds')
  })

  it('explains a network failure', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    const error = await analyzeText('sugar').catch((e) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error.message).toMatch(/Cannot reach the LabelLens service/)
  })
})
