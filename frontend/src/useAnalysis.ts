// All the state of "analyse something and show the answer", in one hook.
//
// The state is a discriminated union: exactly one of idle / loading / done /
// error, each carrying only the data that makes sense for it, so a component
// can never show a result and an error at the same time by mistake.

import { useCallback, useEffect, useReducer, useRef } from 'react'

import { analyzeText as postText, ApiError, scanImage } from './api'
import { prepareImage } from './image'
import type { AnalyzeResponse } from './types'

export interface Shown {
  id: number // request number: a new id tells React this is a new result (resets edits and selections)
  result: AnalyzeResponse
  label: string // what was analysed, e.g. "example: Curd"
  photoUrl: string | null // object URL of the photo, shown next to the verdict
}

export type AnalysisState =
  | { phase: 'idle' }
  | { phase: 'loading'; message: string }
  | { phase: 'done'; shown: Shown }
  | { phase: 'error'; message: string }

type Action =
  | { type: 'start'; message: string }
  | { type: 'success'; shown: Shown }
  | { type: 'failure'; message: string }

function reducer(_state: AnalysisState, action: Action): AnalysisState {
  switch (action.type) {
    case 'start':
      return { phase: 'loading', message: action.message }
    case 'success':
      return { phase: 'done', shown: action.shown }
    case 'failure':
      return { phase: 'error', message: action.message }
  }
}

export function useAnalysis() {
  const [state, dispatch] = useReducer(reducer, { phase: 'idle' } as AnalysisState)
  // Each request gets a number; only the newest may update the screen. Without
  // this, a slow first request finishing after a fast second one would
  // overwrite the newer answer.
  const latest = useRef(0)
  // The photo currently shown. Object URLs hold the image in memory until
  // revoked, so the old one is released whenever it is replaced.
  const photoUrl = useRef<string | null>(null)

  const setPhoto = useCallback((url: string | null) => {
    if (photoUrl.current && photoUrl.current !== url) URL.revokeObjectURL(photoUrl.current)
    photoUrl.current = url
  }, [])

  useEffect(() => () => setPhoto(null), [setPhoto]) // release on unmount

  const run = useCallback(
    async (message: string, request: () => Promise<AnalyzeResponse>, label: string, photo: string | null) => {
      const id = ++latest.current
      dispatch({ type: 'start', message })
      try {
        const result = await request()
        if (id !== latest.current) return // a newer request has started since
        setPhoto(photo)
        dispatch({ type: 'success', shown: { id, result, label, photoUrl: photo } })
      } catch (err) {
        if (id !== latest.current) return
        if (photo && photo !== photoUrl.current) URL.revokeObjectURL(photo)
        dispatch({ type: 'failure', message: err instanceof ApiError ? err.message : 'Something went wrong.' })
      }
    },
    [setPhoto],
  )

  const analyzePhoto = useCallback(
    (file: Blob, filename: string, label: string) => {
      const preview = URL.createObjectURL(file)
      return run(
        'Reading the label…',
        async () => scanImage(await prepareImage(file), filename),
        label,
        preview,
      )
    },
    [run],
  )

  /** keepPhoto: a correction of a scanned photo keeps showing that photo. */
  const analyzeText = useCallback(
    (text: string, label: string, keepPhoto = false) =>
      run('Analysing…', () => postText(text), label, keepPhoto ? photoUrl.current : null),
    [run],
  )

  /** Show a result that is already known (a scan opened from the history). */
  const showSaved = useCallback(
    (result: AnalyzeResponse, label: string) => {
      const id = ++latest.current
      setPhoto(null) // photos are not stored, so a saved scan has none
      dispatch({ type: 'success', shown: { id, result, label, photoUrl: null } })
    },
    [setPhoto],
  )

  /** For failures before any request is sent (e.g. an example photo that did not load). */
  const showError = useCallback((message: string) => {
    latest.current++ // anything still in flight is now out of date
    dispatch({ type: 'failure', message })
  }, [])

  return { state, analyzePhoto, analyzeText, showError, showSaved }
}
