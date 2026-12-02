// Adds DOM matchers such as toBeInTheDocument() to Vitest's expect.
import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

// jsdom has no layout engine, so these browser APIs are missing there.
Element.prototype.scrollIntoView = () => {}
URL.createObjectURL = () => 'blob:test-photo'
URL.revokeObjectURL = () => {}
