import { useState, type FormEvent } from 'react'

import {
  NOT_FOOD_PREFIX,
  NOVA,
  NUTRISCORE,
  certainty,
  flaggedIngredients,
  topReasons,
} from '../presentation'
import type { AnalyzeResponse } from '../types'
import type { Shown } from '../useAnalysis'
import { AskPanel } from './AskPanel'
import { HighlightedList } from './HighlightedList'
import { NameScan } from './NameScan'

interface Props {
  shown: Shown
  /** Re-analyse corrected text (keeps the photo on screen). */
  onCorrect: (text: string) => void
  busy: boolean
  /** Is the LLM for "Ask about this label" running? */
  askAvailable?: boolean
}

export function ResultView({ shown, onCorrect, busy, askAvailable = false }: Props) {
  const { result, label, photoUrl } = shown
  if (result.status !== 'ok' || !result.nova || !result.nutriscore) {
    return <NotScored result={result} onCorrect={onCorrect} busy={busy} />
  }
  const nova = result.nova
  const nutri = result.nutriscore
  const reasons = topReasons(result)
  const flagged = flaggedIngredients(result)

  return (
    <article className="result">
      <p className="muted small">Result for: {label}</p>
      <div className={photoUrl ? 'verdict-with-photo' : ''}>
        <div className="verdicts">
          <div className="verdict">
            <span className={`badge nova-${nova.group}`}>NOVA {nova.group}</span>
            <div>
              <h2>{NOVA[nova.group].title}</h2>
              <p>{NOVA[nova.group].meaning}</p>
              <p className="muted small">
                Processing level · the model is {certainty(nova.confidence)} ({Math.round(nova.confidence * 100)}%)
              </p>
            </div>
          </div>
          <div className="verdict">
            <span className={`badge nutri-${nutri.grade}`}>{nutri.grade.toUpperCase()}</span>
            <div>
              <h2>Nutri-Score {nutri.grade.toUpperCase()}</h2>
              <p>{NUTRISCORE[nutri.grade]}</p>
              <p className="muted small">
                Estimated from the ingredients only (the official score uses the nutrition table), so treat it as
                rough · the model is {certainty(nutri.confidence)} ({Math.round(nutri.confidence * 100)}%)
              </p>
            </div>
          </div>
        </div>
        {photoUrl && (
          <figure className="photo">
            <img src={photoUrl} alt="The photo that was analysed" />
            <figcaption className="muted small">Scanned photo</figcaption>
          </figure>
        )}
      </div>

      {nova.confidence < 0.6 && (
        <p className="warning-box" role="status">
          The model is unsure about the processing level. Check the ingredient text below; if the photo was misread,
          correct it and re-analyse.
        </p>
      )}

      {reasons.length > 0 && (
        <section>
          <h3>Why</h3>
          <ul className="reasons">
            {reasons.map((r) => (
              <li key={r.ingredient}>
                <strong>{r.ingredient}</strong> — {r.why}
              </li>
            ))}
          </ul>
        </section>
      )}

      {flagged.length > 0 && (
        <section>
          <h4>Additives and ultra-processed ingredients on this label</h4>
          <div className="chip-row">
            {flagged.map((f) => (
              <span key={f} className="tag">
                {f}
              </span>
            ))}
          </div>
          <p className="muted small">Looked up in Open Food Facts' ingredient lists, separately from the model.</p>
        </section>
      )}

      <section>
        <h3>The whole list</h3>
        <HighlightedList result={result} />
      </section>

      {result.scan_id && askAvailable && <AskPanel scanId={result.scan_id} result={result} />}
      {result.scan_id && <NameScan scanId={result.scan_id} />}
      {result.ocr && <Correction initial={result.ingredients_text} onCorrect={onCorrect} busy={busy} />}
      <Details result={result} />
    </article>
  )
}

function NotScored({ result, onCorrect, busy }: { result: AnalyzeResponse; onCorrect: (t: string) => void; busy: boolean }) {
  if ((result.reason ?? '').startsWith(NOT_FOOD_PREFIX)) {
    return (
      <article className="result">
        <p className="warning-box" role="status">
          This doesn't look like a food ingredient list, so LabelLens won't guess a score for it.
        </p>
        <p>
          LabelLens reads the <strong>ingredients</strong> section printed on food packets (in English), for example{' '}
          <em>"Ingredients: wheat flour, sugar, palm oil, emulsifier (INS 322)"</em>. Photograph that part of the
          packet, or try one of the examples above.
        </p>
        <details>
          <summary>What was read</summary>
          <p className="muted">{result.ingredients_text || '(nothing)'}</p>
        </details>
      </article>
    )
  }
  return (
    <article className="result">
      <p className="warning-box" role="status">
        Could not read this label: {result.reason}.
      </p>
      <p>
        <strong>Tips for a better photo:</strong> lay the packet flat, avoid glare from lights, and fill the frame with
        the ingredient list. Or type the ingredients yourself:
      </p>
      <Correction initial={result.ingredients_text} onCorrect={onCorrect} busy={busy} open />
    </article>
  )
}

function Correction({
  initial,
  onCorrect,
  busy,
  open = false,
}: {
  initial: string
  onCorrect: (t: string) => void
  busy: boolean
  open?: boolean
}) {
  const [text, setText] = useState(initial)

  function submit(event: FormEvent) {
    event.preventDefault()
    if (text.trim()) onCorrect(text)
  }

  return (
    <details className="correction" open={open}>
      <summary>{open ? 'Type the ingredients' : 'Did the camera misread something? Edit the text and re-analyse'}</summary>
      <form onSubmit={submit}>
        <label htmlFor="correction-text" className="visually-hidden">
          Ingredients
        </label>
        <textarea id="correction-text" rows={5} value={text} onChange={(e) => setText(e.target.value)} />
        <button type="submit" className="primary" disabled={busy || !text.trim()}>
          Re-analyse
        </button>
      </form>
    </details>
  )
}

function Details({ result }: { result: AnalyzeResponse }) {
  return (
    <details className="details">
      <summary>Details for the curious</summary>
      <p className="muted small">
        Influence = drop in the model's log-odds for its verdict when the ingredient is removed (positive = pushed
        towards it).
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Ingredient</th>
              <th>Influence</th>
              <th>Note</th>
            </tr>
          </thead>
          <tbody>
            {result.ingredients.map((i, index) => (
              <tr key={index}>
                <td>{i.text}</td>
                <td className="num">{i.influence === null ? '—' : i.influence.toFixed(2)}</td>
                <td>{i.note ?? ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        {result.ocr && `OCR: ${result.ocr.engine}, confidence ${result.ocr.confidence?.toFixed(2) ?? 'n/a'} · `}
        Time: {Object.entries(result.timings_ms).map(([k, v]) => `${k} ${Math.round(v)} ms`).join(', ')}
      </p>
    </details>
  )
}
