import { describe, expect, it, vi } from 'vitest'

import { clientId } from './clientId'

const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/

describe('clientId', () => {
  it('is made once and kept in localStorage', () => {
    localStorage.clear()
    const id = clientId()
    expect(id).toMatch(UUID_V4)
    expect(localStorage.getItem('labellens-client-id')).toBe(id)
    expect(clientId()).toBe(id)
  })

  it('works without crypto.randomUUID (a phone on plain http)', () => {
    localStorage.clear()
    const real = globalThis.crypto
    vi.stubGlobal('crypto', { getRandomValues: <T extends ArrayBufferView>(a: T) => real.getRandomValues(a as never) as T })
    expect(clientId()).toMatch(UUID_V4)
  })

  it('still works when storage is blocked', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    const id = clientId()
    expect(id).toMatch(UUID_V4)
    expect(clientId()).toBe(id) // stable for this page load
  })
})
