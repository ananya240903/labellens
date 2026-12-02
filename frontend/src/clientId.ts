// An anonymous id for this browser, sent as X-Client-Id so the API can keep a
// scan history per visitor without accounts. Made once and kept in
// localStorage; if storage is blocked (some private modes), it lasts until the
// page is reloaded, and the history with it.

const KEY = 'labellens-client-id'
let fallback: string | null = null

function newId(): string {
  if (typeof crypto.randomUUID === 'function') return crypto.randomUUID()
  // crypto.randomUUID needs a secure context (https or localhost); on a phone
  // over plain http (http://192.168.x.x) it is missing, so build a v4 UUID by hand.
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  bytes[6] = (bytes[6] & 0x0f) | 0x40 // version 4
  bytes[8] = (bytes[8] & 0x3f) | 0x80 // RFC 4122 variant
  const hex = [...bytes].map((b) => b.toString(16).padStart(2, '0')).join('')
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`
}

export function clientId(): string {
  try {
    let id = localStorage.getItem(KEY)
    if (!id) {
      id = newId()
      localStorage.setItem(KEY, id)
    }
    return id
  } catch {
    fallback ??= newId()
    return fallback
  }
}
