import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import App from './App'
import { jsonResponse, okResult } from './test/fixtures'
import type { AskResponse } from './types'

function answer(overrides: Partial<AskResponse> = {}): AskResponse {
  return {
    question: 'What is E102?',
    answer: 'E102 is tartrazine, a colour.',
    answerable: true,
    citations: [{ id: 6, kind: 'note:e102', text: 'E102 (tartrazine) is a food additive used as: colour.' }],
    warnings: [],
    model: 'qwen3:4b',
    seconds: 4.2,
    disclaimer: 'Informational only.',
    ...overrides,
  }
}

/** Fake API: analysis returns a saved scan; /ask returns `reply` (or an HTTP error). */
function fakeApi(askAvailable: boolean, reply: AskResponse | { status: number; detail: string } = answer()) {
  const asked: Array<{ path: string; question: string }> = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (path: string, init: RequestInit = {}) => {
      if (path === '/health') return jsonResponse({ status: 'ok', model: 'm', ocr_engine: 'o', ask_available: askAvailable })
      if (path.endsWith('/ask')) {
        asked.push({ path, question: JSON.parse(String(init.body)).question })
        return 'status' in reply ? jsonResponse({ detail: reply.detail }, reply.status) : jsonResponse(reply)
      }
      return jsonResponse(okResult({ scan_id: 'scan-42' }))
    }),
  )
  return asked
}

async function showResult() {
  render(<App />)
  await userEvent.click(screen.getByRole('button', { name: 'Chocolate milk' }))
  await screen.findByText('NOVA 4')
}

describe('Ask about this label', () => {
  it('is hidden when the language model is not running', async () => {
    fakeApi(false)
    await showResult()
    expect(screen.queryByRole('heading', { name: 'Ask about this label' })).not.toBeInTheDocument()
  })

  it('offers questions built from the result and asks about this scan', async () => {
    const asked = fakeApi(true)
    await showResult()
    expect(await screen.findByRole('heading', { name: 'Ask about this label' })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'What is E102?' }))

    expect(await screen.findByText('E102 is tartrazine, a colour.')).toBeInTheDocument()
    expect(asked).toEqual([{ path: '/scans/scan-42/ask', question: 'What is E102?' }])
    await userEvent.click(screen.getByText('Based on 1 fact'))
    expect(screen.getByText('E102 (tartrazine) is a food additive used as: colour.')).toBeVisible()
  })

  it('sends a typed question', async () => {
    const asked = fakeApi(true)
    await showResult()
    await userEvent.type(await screen.findByLabelText('Your question about this label'), 'Is there palm oil?')
    await userEvent.click(screen.getByRole('button', { name: 'Ask' }))
    await screen.findByText('E102 is tartrazine, a colour.')
    expect(asked[0].question).toBe('Is there palm oil?')
    expect(screen.getByLabelText('Your question about this label')).toHaveValue('') // cleared for the next one
  })

  it('marks an answer that cites nothing as unverified', async () => {
    fakeApi(true, answer({ citations: [], warnings: ['unverified: the answer cites no facts'] }))
    await showResult()
    await userEvent.click(await screen.findByRole('button', { name: 'How much sugar does it have?' }))
    expect(await screen.findByText(/Unverified/)).toBeInTheDocument()
    expect(screen.queryByText(/Based on/)).not.toBeInTheDocument()
  })

  it('shows a declined answer as such', async () => {
    fakeApi(true, answer({ answer: 'LabelLens does not know the sugar content.', answerable: false, citations: [] }))
    await showResult()
    await userEvent.click(await screen.findByRole('button', { name: 'How much sugar does it have?' }))
    const text = await screen.findByText('LabelLens does not know the sugar content.')
    expect(text).toHaveClass('declined')
  })

  it("shows the server's message when the model is unavailable", async () => {
    fakeApi(true, { status: 503, detail: 'Questions need the local language model (Ollama), which is not running.' })
    await showResult()
    await userEvent.click(await screen.findByRole('button', { name: 'Is this okay to eat every day?' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Ollama')
  })
})
