import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import App from './App'
import { jsonResponse, okResult } from './test/fixtures'
import type { AnalyzeResponse } from './types'

/** A fake backend: answers by path, and records which paths were called. */
function fakeBackend(answers: Partial<Record<'/analyze' | '/scan', AnalyzeResponse | Error>>) {
  const calls: string[] = []
  const fetchMock = vi.fn(async (path: string) => {
    if (path === '/health') return jsonResponse({ status: 'ok', model: 'm', ocr_engine: 'o', ask_available: false })
    calls.push(path)
    if (path.startsWith('/examples/')) return new Response(new Blob(['photo'], { type: 'image/jpeg' }))
    const answer = answers[path as '/analyze' | '/scan']
    if (answer instanceof Error) throw answer
    return jsonResponse(answer)
  })
  vi.stubGlobal('fetch', fetchMock)
  return calls
}

describe('App', () => {
  it('shows a plain-language verdict for a text example', async () => {
    const calls = fakeBackend({ '/analyze': okResult() })
    render(<App />)
    await userEvent.click(screen.getByRole('button', { name: 'Chocolate milk' }))

    expect(await screen.findByText('NOVA 4')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Ultra-processed' })).toBeInTheDocument()
    expect(screen.getByText('Result for: example: Chocolate milk')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Why' })).toBeInTheDocument()
    expect(screen.getByText('E102 tartrazine')).toBeInTheDocument()
    expect(calls).toEqual(['/analyze'])
  })

  it('explains when the text is not an ingredient list', async () => {
    fakeBackend({
      '/analyze': okResult({
        status: 'could_not_read',
        reason: 'this does not look like a food ingredient list (or it is not in English)',
        nova: null,
        nutriscore: null,
        ingredients: [],
      }),
    })
    render(<App />)
    await userEvent.click(screen.getByRole('tab', { name: 'Type or paste' }))
    await userEvent.type(screen.getByLabelText('Ingredient list'), 'meeting notes, budget, hiring plan')
    await userEvent.click(screen.getByRole('button', { name: 'Analyse' }))

    expect(await screen.findByText(/doesn't look like a food ingredient list/)).toBeInTheDocument()
    expect(screen.queryByText(/NOVA \d/)).not.toBeInTheDocument()
  })

  it('shows a clear error when the service is down', async () => {
    fakeBackend({ '/analyze': new TypeError('Failed to fetch') })
    render(<App />)
    await userEvent.click(screen.getByRole('button', { name: 'Curd' }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/Cannot reach the LabelLens service/)
  })

  it('scans a photo, then re-analyses corrected text and keeps the photo', async () => {
    const scanned = okResult({ ocr: { engine: 'rapidocr', confidence: 0.95, header_found: true } })
    const calls = fakeBackend({ '/scan': scanned, '/analyze': okResult({ nova: { ...scanned.nova!, group: 3 } }) })
    render(<App />)
    await userEvent.upload(screen.getByTestId('photo-input'), new File(['img'], 'packet.jpg', { type: 'image/jpeg' }))

    expect(await screen.findByAltText('The photo that was analysed')).toBeInTheDocument()
    await userEvent.click(screen.getByText(/Did the camera misread something/))
    const box = screen.getByLabelText('Ingredients')
    await userEvent.clear(box)
    await userEvent.type(box, 'wheat flour, salt')
    await userEvent.click(screen.getByRole('button', { name: 'Re-analyse' }))

    expect(await screen.findByText('NOVA 3')).toBeInTheDocument()
    expect(screen.getByText('Result for: your corrected text')).toBeInTheDocument()
    expect(screen.getByAltText('The photo that was analysed')).toBeInTheDocument()
    expect(calls).toEqual(['/scan', '/analyze'])
  })

  it('refuses a file that is not an image', async () => {
    const calls = fakeBackend({})
    render(<App />)
    // applyAccept: false lets the test hand over a file the picker would normally hide.
    await userEvent.setup({ applyAccept: false }).upload(
      screen.getByTestId('photo-input'),
      new File(['%PDF'], 'notes.pdf', { type: 'application/pdf' }),
    )
    expect(screen.getByRole('alert')).toHaveTextContent('not an image')
    expect(calls).toEqual([])
  })

  it('shows an ingredient note when it is tapped', async () => {
    fakeBackend({ '/analyze': okResult() })
    render(<App />)
    await userEvent.click(screen.getByRole('button', { name: 'Curd' }))
    await userEvent.click(await screen.findByRole('button', { name: 'colour (e102)]' }))
    expect(screen.getByText('additive E102 (tartrazine): colour')).toBeInTheDocument()
  })

  it('opens an ingredient note from the keyboard', async () => {
    fakeBackend({ '/analyze': okResult() })
    render(<App />)
    await userEvent.click(screen.getByRole('button', { name: 'Curd' }))
    const item = await screen.findByRole('button', { name: 'flavouring' })
    item.focus()
    await userEvent.keyboard('{Enter}')
    expect(item).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText("contains 'flavouring', a typical ultra-processed ingredient")).toBeInTheDocument()
  })

  it('disables the inputs while a request is running', async () => {
    let release: (r: Response) => void = () => {}
    vi.stubGlobal('fetch', vi.fn(() => new Promise<Response>((resolve) => (release = resolve))))
    render(<App />)
    await userEvent.click(screen.getByRole('button', { name: 'Curd' }))

    expect(screen.getByText('Analysing…')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Mustard oil' })).toBeDisabled()
    release(jsonResponse(okResult()))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Mustard oil' })).toBeEnabled())
  })
})
