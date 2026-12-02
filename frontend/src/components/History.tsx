// This browser's past scans: newest first, a page at a time, each one can be
// opened, named or deleted.

import { useCallback, useEffect, useState } from 'react'

import { ApiError, deleteScan, getScan, listScans, renameScan } from '../api'
import { formatWhen } from '../presentation'
import type { AnalyzeResponse, ScanSummary } from '../types'

const PAGE_SIZE = 10

interface Props {
  onOpen: (result: AnalyzeResponse, label: string) => void
}

export function History({ onOpen }: Props) {
  const [items, setItems] = useState<ScanSummary[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [editing, setEditing] = useState<string | null>(null) // id of the scan being renamed

  // The first page, when the screen opens. State is only set when the answer
  // arrives, and not at all if the visitor has left the screen by then
  // (`active`), so a slow response cannot update a screen that is gone.
  useEffect(() => {
    let active = true
    listScans(PAGE_SIZE, 0)
      .then((page) => {
        if (!active) return
        setItems(page.items)
        setTotal(page.total)
      })
      .catch((err) => active && setError(err instanceof ApiError ? err.message : 'Could not load your history.'))
      .finally(() => active && setLoading(false))
    return () => {
      active = false
    }
  }, [])

  // Later pages, appended to the list ("Load more").
  const loadMore = useCallback(async (offset: number) => {
    setLoading(true)
    setError(null)
    try {
      const page = await listScans(PAGE_SIZE, offset)
      setItems((current) => [...current, ...page.items])
      setTotal(page.total)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Could not load more scans.')
    } finally {
      setLoading(false)
    }
  }, [])

  async function open(scan: ScanSummary) {
    try {
      const detail = await getScan(scan.id)
      onOpen(detail.result, `${scan.name ?? 'saved scan'} (${formatWhen(scan.created_at)})`)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Could not open that scan.')
    }
  }

  async function rename(scan: ScanSummary, name: string) {
    try {
      const updated = await renameScan(scan.id, name.trim() || null)
      setItems((current) => current.map((s) => (s.id === scan.id ? updated : s)))
      setEditing(null)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Could not rename that scan.')
    }
  }

  async function remove(scan: ScanSummary) {
    if (!window.confirm(`Delete "${scan.name ?? scan.preview}" from your history?`)) return
    // Optimistic update: remove it from the screen at once, and put it back if
    // the server refuses. The list feels instant on a slow connection.
    const before = items
    setItems((current) => current.filter((s) => s.id !== scan.id))
    setTotal((t) => t - 1)
    try {
      await deleteScan(scan.id)
    } catch (err) {
      setItems(before)
      setTotal((t) => t + 1)
      setError(err instanceof ApiError ? err.message : 'Could not delete that scan.')
    }
  }

  return (
    <section aria-labelledby="history-title">
      <h2 id="history-title" className="section-title">
        Your scans
      </h2>
      <p className="muted small">
        Saved in this browser only, without an account. Photos are not stored, only what was read from them.
      </p>
      {error && (
        <p className="error-box" role="alert">
          {error}
        </p>
      )}
      {!loading && !error && items.length === 0 && (
        <p className="muted">No scans yet. Scan a label or try an example, and it will appear here.</p>
      )}
      <ul className="history" aria-label="Saved scans">
        {items.map((scan) => (
          <li key={scan.id} className="history-item">
            <div className="history-badges" aria-hidden="true">
              {scan.nova_group && <span className={`mini-badge nova-${scan.nova_group}`}>{scan.nova_group}</span>}
              {scan.nutriscore_grade && (
                <span className={`mini-badge nutri-${scan.nutriscore_grade}`}>{scan.nutriscore_grade.toUpperCase()}</span>
              )}
            </div>
            <div className="history-main">
              {editing === scan.id ? (
                <RenameForm initial={scan.name ?? ''} onSave={(name) => rename(scan, name)} onCancel={() => setEditing(null)} />
              ) : (
                <button type="button" className="link-button" onClick={() => open(scan)}>
                  <span className="history-name">{scan.name ?? scan.preview}</span>
                  <span className="visually-hidden">
                    {scan.nova_group ? `, NOVA ${scan.nova_group}` : ''}
                    {scan.nutriscore_grade ? `, Nutri-Score ${scan.nutriscore_grade.toUpperCase()}` : ''}
                  </span>
                </button>
              )}
              <span className="muted small">
                {scan.kind === 'photo' ? 'Photo' : 'Text'} · {formatWhen(scan.created_at)}
              </span>
            </div>
            {editing !== scan.id && (
              <div className="history-actions">
                <button type="button" className="small-button" onClick={() => setEditing(scan.id)} aria-label={`Rename ${scan.name ?? 'scan'}`}>
                  Rename
                </button>
                <button type="button" className="small-button" onClick={() => remove(scan)} aria-label={`Delete ${scan.name ?? 'scan'}`}>
                  Delete
                </button>
              </div>
            )}
          </li>
        ))}
      </ul>
      {loading && (
        <p className="loading">
          <span className="spinner" aria-hidden="true" /> Loading…
        </p>
      )}
      {!loading && items.length < total && (
        <button type="button" className="chip" onClick={() => loadMore(items.length)}>
          Load more ({total - items.length} more)
        </button>
      )}
    </section>
  )
}

function RenameForm({ initial, onSave, onCancel }: { initial: string; onSave: (n: string) => void; onCancel: () => void }) {
  const [name, setName] = useState(initial)
  return (
    <form
      className="rename-form"
      onSubmit={(e) => {
        e.preventDefault()
        onSave(name)
      }}
    >
      <label htmlFor="rename-input" className="visually-hidden">
        Product name
      </label>
      <input
        id="rename-input"
        value={name}
        maxLength={120}
        autoFocus
        placeholder="Product name"
        onChange={(e) => setName(e.target.value)}
        onKeyDown={(e) => e.key === 'Escape' && onCancel()}
      />
      <button type="submit" className="small-button">
        Save
      </button>
      <button type="button" className="small-button" onClick={onCancel}>
        Cancel
      </button>
    </form>
  )
}
