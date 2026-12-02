// "Name this product": saves a name on the history entry for this result.

import { useState, type FormEvent } from 'react'

import { ApiError, renameScan } from '../api'

export function NameScan({ scanId }: { scanId: string }) {
  const [name, setName] = useState('')
  const [status, setStatus] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle')
  const [message, setMessage] = useState('')

  async function save(event: FormEvent) {
    event.preventDefault()
    setStatus('saving')
    try {
      await renameScan(scanId, name.trim() || null)
      setStatus('saved')
      setMessage(name.trim() ? 'Saved to your scans.' : 'Name removed.')
    } catch (err) {
      setStatus('error')
      setMessage(err instanceof ApiError ? err.message : 'Could not save the name.')
    }
  }

  return (
    <form className="name-scan" onSubmit={save}>
      <label htmlFor="scan-name">Name this product (saved in “Your scans”)</label>
      <div className="inline-form">
        <input
          id="scan-name"
          value={name}
          maxLength={120}
          placeholder="e.g. Choco brownie"
          onChange={(e) => {
            setName(e.target.value)
            setStatus('idle')
          }}
        />
        <button type="submit" className="small-button" disabled={status === 'saving'}>
          Save
        </button>
      </div>
      {(status === 'saved' || status === 'error') && (
        <p className={status === 'error' ? 'warning-text small' : 'muted small'} role="status">
          {message}
        </p>
      )}
    </form>
  )
}
