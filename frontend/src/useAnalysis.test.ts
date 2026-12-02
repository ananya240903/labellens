import { act, renderHook, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { jsonResponse, okResult } from './test/fixtures'
import { useAnalysis } from './useAnalysis'

describe('useAnalysis', () => {
  it('keeps the newest answer when an older request finishes last', async () => {
    // Two requests in flight; the first one is slow and answers last.
    const release: Array<(r: Response) => void> = []
    vi.stubGlobal('fetch', vi.fn(() => new Promise<Response>((resolve) => release.push(resolve))))
    const { result } = renderHook(() => useAnalysis())

    act(() => {
      result.current.analyzeText('older', 'first')
      result.current.analyzeText('newer', 'second')
    })
    await waitFor(() => expect(release).toHaveLength(2))

    await act(async () => release[1](jsonResponse(okResult({ ingredients_text: 'newer' }))))
    await act(async () => release[0](jsonResponse(okResult({ ingredients_text: 'older' }))))

    const state = result.current.state
    expect(state.phase).toBe('done')
    if (state.phase === 'done') {
      expect(state.shown.label).toBe('second')
      expect(state.shown.result.ingredients_text).toBe('newer')
    }
  })

  it('releases the old photo when a new result replaces it', async () => {
    const revoke = vi.spyOn(URL, 'revokeObjectURL')
    let n = 0
    vi.spyOn(URL, 'createObjectURL').mockImplementation(() => `blob:photo-${++n}`)
    vi.stubGlobal('fetch', vi.fn(async () => jsonResponse(okResult())))
    const { result } = renderHook(() => useAnalysis())

    await act(async () => result.current.analyzePhoto(new Blob(['a']), 'a.jpg', 'first photo'))
    await act(async () => result.current.analyzePhoto(new Blob(['b']), 'b.jpg', 'second photo'))

    expect(revoke).toHaveBeenCalledWith('blob:photo-1')
    const state = result.current.state
    expect(state.phase === 'done' && state.shown.photoUrl).toBe('blob:photo-2')
  })

  it('keeps the photo for a correction', async () => {
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:photo')
    vi.stubGlobal('fetch', vi.fn(async () => jsonResponse(okResult())))
    const { result } = renderHook(() => useAnalysis())

    await act(async () => result.current.analyzePhoto(new Blob(['a']), 'a.jpg', 'photo'))
    await act(async () => result.current.analyzeText('fixed text', 'correction', true))

    const state = result.current.state
    expect(state.phase === 'done' && state.shown.photoUrl).toBe('blob:photo')
  })
})
