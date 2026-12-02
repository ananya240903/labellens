import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// The FastAPI backend (uvicorn labellens.api.main:app --port 8000).
const API = process.env.LABELLENS_API_URL ?? 'http://localhost:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    host: true, // also reachable from a phone on the same Wi-Fi
    // Development only: forward API calls to FastAPI, so the browser sees a
    // single origin and no CORS setup is needed. In production FastAPI serves
    // the built app itself, at the same origin.
    proxy: {
      '/analyze': API,
      '/scan': API,
      '/health': API,
    },
  },
  test: {
    environment: 'jsdom',
    setupFiles: './src/test/setup.ts',
  },
})
