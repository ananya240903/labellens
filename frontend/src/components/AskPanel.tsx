// "Ask about this label": questions answered by a local LLM from this scan's
// facts only (see src/labellens/api/ask.py). Each answer shows the facts it is
// based on, so the reader can check it.

import { useState, type FormEvent } from 'react'

import { ApiError, askAboutScan } from '../api'
import { suggestedQuestions } from '../presentation'
import type { AnalyzeResponse, AskResponse } from '../types'

interface Props {
  scanId: string
  result: AnalyzeResponse
}

export function AskPanel({ scanId, result }: Props) {
  const [question, setQuestion] = useState('')
  const [answers, setAnswers] = useState<AskResponse[]>([])
  const [pending, setPending] = useState<string | null>(null) // the question being answered
  const [error, setError] = useState<string | null>(null)

  async function ask(q: string) {
    const text = q.trim()
    if (!text || pending) return
    setPending(text)
    setError(null)
    try {
      const answer = await askAboutScan(scanId, text)
      setAnswers((current) => [...current, answer])
      setQuestion('')
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Could not get an answer.')
    } finally {
      setPending(null)
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    void ask(question)
  }

  return (
    <section className="ask" aria-labelledby="ask-title">
      <h3 id="ask-title">Ask about this label</h3>
      <p className="muted small">
        Answered by a small language model using only what LabelLens found on this label. It says so when it does
        not know, and it does not give medical advice.
      </p>

      <div className="chip-row">
        {suggestedQuestions(result).map((q) => (
          <button key={q} type="button" className="chip" onClick={() => ask(q)} disabled={pending !== null}>
            {q}
          </button>
        ))}
      </div>

      <ol className="answers" aria-live="polite">
        {answers.map((a, index) => (
          <li key={index} className="qa">
            <p className="q">{a.question}</p>
            <p className={`a${a.answerable ? '' : ' declined'}`}>{a.answer}</p>
            {a.warnings.some((w) => w.startsWith('unverified')) && (
              <p className="warning-text small">Unverified: this answer does not point to any fact. Treat it with care.</p>
            )}
            {a.citations.length > 0 && (
              <details className="sources">
                <summary>
                  Based on {a.citations.length} {a.citations.length === 1 ? 'fact' : 'facts'}
                </summary>
                <ul>
                  {a.citations.map((c) => (
                    <li key={c.id}>{c.text}</li>
                  ))}
                </ul>
              </details>
            )}
          </li>
        ))}
        {pending && (
          <li className="qa">
            <p className="q">{pending}</p>
            <p className="loading">
              <span className="spinner" aria-hidden="true" /> Thinking… (a few seconds)
            </p>
          </li>
        )}
      </ol>

      {error && (
        <p className="error-box" role="alert">
          {error}
        </p>
      )}

      <form onSubmit={submit} className="inline-form ask-form">
        <label htmlFor="ask-input" className="visually-hidden">
          Your question about this label
        </label>
        <input
          id="ask-input"
          value={question}
          maxLength={300}
          placeholder="e.g. What is INS 471?"
          onChange={(e) => setQuestion(e.target.value)}
        />
        <button type="submit" className="primary" disabled={pending !== null || !question.trim()}>
          Ask
        </button>
      </form>
    </section>
  )
}
