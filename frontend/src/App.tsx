import { useEffect, useRef, useState } from 'react'

import { getHealth } from './api'
import { About } from './components/About'
import { ExamplePicker } from './components/ExamplePicker'
import { History } from './components/History'
import { PhotoInput } from './components/PhotoInput'
import { ResultView } from './components/ResultView'
import { TextInput } from './components/TextInput'
import type { Example } from './examples'
import { useAnalysis } from './useAnalysis'

type Tab = 'photo' | 'text'
type View = 'scan' | 'history'

export default function App() {
  const { state, analyzePhoto, analyzeText, showError, showSaved } = useAnalysis()
  const [view, setView] = useState<View>('scan')
  const [tab, setTab] = useState<Tab>('photo')
  const busy = state.phase === 'loading'
  const resultRef = useRef<HTMLDivElement>(null)
  // "Ask about this label" needs the local LLM; the server says whether it is up.
  const [askAvailable, setAskAvailable] = useState(false)

  useEffect(() => {
    let active = true
    getHealth()
      .then((health) => active && setAskAvailable(Boolean(health.ask_available)))
      .catch(() => active && setAskAvailable(false))
    return () => {
      active = false
    }
  }, [])

  // Bring each new result (or error) into view: on a phone it appears below
  // the inputs, off screen, and the page would otherwise look unchanged.
  const shownId = state.phase === 'done' ? state.shown.id : null
  useEffect(() => {
    if (state.phase === 'done' || state.phase === 'error') {
      resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
      resultRef.current?.focus({ preventScroll: true }) // screen readers announce the new content
    }
  }, [shownId, state.phase])

  async function pickExample(example: Example) {
    if (example.kind === 'text') {
      analyzeText(example.text, `example: ${example.label}`)
      return
    }
    try {
      const response = await fetch(example.url)
      if (!response.ok) throw new Error(String(response.status))
      analyzePhoto(await response.blob(), example.url.split('/').pop() ?? 'example.jpg', `example: ${example.label}`)
    } catch {
      showError('Could not load the example photo. Please try again.')
    }
  }

  return (
    <main className="page">
      <header>
        <div className="topbar">
          <h1>LabelLens</h1>
          <nav aria-label="Main">
            <button
              type="button"
              className="nav-link"
              aria-current={view === 'scan' ? 'page' : undefined}
              onClick={() => setView('scan')}
            >
              Scan
            </button>
            <button
              type="button"
              className="nav-link"
              aria-current={view === 'history' ? 'page' : undefined}
              onClick={() => setView('history')}
            >
              Your scans
            </button>
          </nav>
        </div>
        <p className="lead">
          Photograph the ingredient list on a food packet to see <strong>how processed</strong> it is and{' '}
          <strong>which ingredients</strong> make it so.
        </p>
      </header>

      {view === 'history' ? (
        <History
          onOpen={(result, label) => {
            showSaved(result, label)
            setView('scan')
          }}
        />
      ) : (
        <>
          <ExamplePicker onPick={pickExample} disabled={busy} />

          <section className="card inputs">
            <div role="tablist" aria-label="How to enter the label" className="tabs">
              <button role="tab" type="button" aria-selected={tab === 'photo'} onClick={() => setTab('photo')}>
                Photo
              </button>
              <button role="tab" type="button" aria-selected={tab === 'text'} onClick={() => setTab('text')}>
                Type or paste
              </button>
            </div>
            <div role="tabpanel">
              {tab === 'photo' ? (
                <PhotoInput onPhoto={(file) => analyzePhoto(file, file.name, `your photo (${file.name})`)} disabled={busy} />
              ) : (
                <TextInput onSubmit={(text) => analyzeText(text, 'your text')} disabled={busy} />
              )}
            </div>
          </section>

          <div ref={resultRef} tabIndex={-1} className="result-area" aria-live="polite" aria-busy={busy}>
            {state.phase === 'loading' && (
              <p className="loading">
                <span className="spinner" aria-hidden="true" /> {state.message}
              </p>
            )}
            {state.phase === 'error' && (
              <p className="error-box" role="alert">
                {state.message}
              </p>
            )}
            {state.phase === 'done' && (
              <ResultView
                key={state.shown.id}
                shown={state.shown}
                onCorrect={(text) => analyzeText(text, 'your corrected text', true)}
                busy={busy}
                askAvailable={askAvailable}
              />
            )}
          </div>
        </>
      )}

      <About />
      <footer className="muted small">
        Informational only: an estimate from the ingredient list, not dietary or medical advice. Trained on data from
        Open Food Facts (ODbL).
      </footer>
    </main>
  )
}
