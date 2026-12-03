import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import App from './App'
import { jsonResponse, okResult } from './test/fixtures'
import type { ScanSummary } from './types'

function summary(n: number, overrides: Partial<ScanSummary> = {}): ScanSummary {
  return {
    id: `scan-${n}`,
    created_at: new Date(Date.now() - n * 60_000 * 90).toISOString(),
    kind: 'text',
    name: null,
    status: 'ok',
    nova_group: 4,
    nutriscore_grade: 'e',
    preview: `sugar, palm oil, item ${n}`,
    ...overrides,
  }
}

/** A fake history API with `count` saved scans. Records "METHOD path" for each call. */
function fakeHistory(count: number, options: { failDelete?: boolean } = {}) {
  let scans = Array.from({ length: count }, (_, i) => summary(i + 1))
  const calls: string[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (path: string, init: RequestInit = {}) => {
      const method = init.method ?? 'GET'
      if (path === '/health') return jsonResponse({ status: 'ok', model: 'm', ocr_engine: 'o', ask_available: false })
      calls.push(`${method} ${path}`)
      const url = new URL(path, 'http://test')
      const id = url.pathname.split('/')[2]
      if (url.pathname === '/scans') {
        const limit = Number(url.searchParams.get('limit'))
        const offset = Number(url.searchParams.get('offset'))
        return jsonResponse({ items: scans.slice(offset, offset + limit), total: scans.length, limit, offset })
      }
      if (method === 'GET') {
        const scan = scans.find((s) => s.id === id)!
        return jsonResponse({ ...scan, result: okResult({ scan_id: id, ingredients_text: scan.preview }) })
      }
      if (method === 'PATCH') {
        const name = JSON.parse(String(init.body)).name
        if (!scans.some((s) => s.id === id)) scans = [{ ...summary(0), id }, ...scans] // a scan saved just now
        scans = scans.map((s) => (s.id === id ? { ...s, name } : s))
        return jsonResponse(scans.find((s) => s.id === id))
      }
      if (method === 'DELETE') {
        if (options.failDelete) return jsonResponse({ detail: 'database is busy' }, 503)
        scans = scans.filter((s) => s.id !== id)
        return new Response(null, { status: 204 })
      }
      return jsonResponse(okResult({ scan_id: 'new-scan' }))
    }),
  )
  return calls
}

async function openHistory() {
  render(<App />)
  await userEvent.click(screen.getByRole('button', { name: 'Your scans' }))
  return screen.findByRole('heading', { name: 'Your scans' })
}

describe('scan history', () => {
  it('lists saved scans newest first, and pages with "Load more"', async () => {
    const calls = fakeHistory(12)
    await openHistory()
    expect(await screen.findByText('sugar, palm oil, item 1')).toBeInTheDocument()
    const rows = () => within(screen.getByRole('list', { name: 'Saved scans' })).getAllByRole('listitem')
    expect(rows()).toHaveLength(10)

    await userEvent.click(screen.getByRole('button', { name: 'Load more (2 more)' }))
    await waitFor(() => expect(rows()).toHaveLength(12))
    expect(calls).toEqual(['GET /scans?limit=10&offset=0', 'GET /scans?limit=10&offset=10'])
    expect(screen.queryByRole('button', { name: /Load more/ })).not.toBeInTheDocument()
  })

  it('says so when there are no scans yet', async () => {
    fakeHistory(0)
    await openHistory()
    expect(await screen.findByText(/No scans yet/)).toBeInTheDocument()
  })

  it('opens a saved scan as a full result', async () => {
    fakeHistory(3)
    await openHistory()
    await userEvent.click(await screen.findByRole('button', { name: /sugar, palm oil, item 2/ }))
    expect(await screen.findByText('NOVA 4')).toBeInTheDocument()
    expect(screen.getByText(/Result for: saved scan/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Scan' })).toHaveAttribute('aria-current', 'page')
  })

  it('renames a scan', async () => {
    const calls = fakeHistory(2)
    await openHistory()
    const item = (await screen.findByText('sugar, palm oil, item 1')).closest('li')!
    await userEvent.click(within(item).getByRole('button', { name: /Rename/ }))
    await userEvent.type(screen.getByLabelText('Product name'), 'Choco bar')
    await userEvent.click(screen.getByRole('button', { name: 'Save' }))
    expect(await screen.findByText('Choco bar')).toBeInTheDocument()
    expect(calls).toContain('PATCH /scans/scan-1')
  })

  it('deletes a scan at once, after confirmation', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    fakeHistory(2)
    await openHistory()
    const item = (await screen.findByText('sugar, palm oil, item 1')).closest('li')!
    await userEvent.click(within(item).getByRole('button', { name: /Delete/ }))
    expect(screen.queryByText('sugar, palm oil, item 1')).not.toBeInTheDocument()
    expect(screen.getByText('sugar, palm oil, item 2')).toBeInTheDocument()
  })

  it('keeps a scan when deleting is cancelled', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(false)
    const calls = fakeHistory(1)
    await openHistory()
    const item = (await screen.findByText('sugar, palm oil, item 1')).closest('li')!
    await userEvent.click(within(item).getByRole('button', { name: /Delete/ }))
    expect(screen.getByText('sugar, palm oil, item 1')).toBeInTheDocument()
    expect(calls.some((c) => c.startsWith('DELETE'))).toBe(false)
  })

  it('puts a scan back if the server refuses to delete it', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    fakeHistory(1, { failDelete: true })
    await openHistory()
    const item = (await screen.findByText('sugar, palm oil, item 1')).closest('li')!
    await userEvent.click(within(item).getByRole('button', { name: /Delete/ }))
    expect(await screen.findByRole('alert')).toHaveTextContent('database is busy')
    expect(screen.getByText('sugar, palm oil, item 1')).toBeInTheDocument()
  })

  it('offers to name a fresh result, and saves the name', async () => {
    const calls = fakeHistory(0)
    render(<App />)
    await userEvent.click(screen.getByRole('button', { name: 'Curd' }))
    await userEvent.type(await screen.findByLabelText(/Name this product/), 'Amul curd')
    await userEvent.click(screen.getByRole('button', { name: 'Save' }))
    expect(await screen.findByText('Saved to your scans.')).toBeInTheDocument()
    expect(calls).toContain('PATCH /scans/new-scan')
  })
})
