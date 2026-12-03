// Turns an API response into plain language. Pure functions, no React, so
// they are easy to test. Same rules as app/presentation.py (the Streamlit UI).

import type { AnalyzeResponse, IngredientInfluence, NutriGrade } from './types'

export const NOVA: Record<number, { title: string; meaning: string }> = {
  1: {
    title: 'Unprocessed or minimally processed',
    meaning: 'Whole foods with little or nothing added, such as milk, rice, plain dal or fresh vegetables.',
  },
  2: {
    title: 'Processed culinary ingredient',
    meaning: 'A cooking ingredient extracted from a food, such as oil, butter, sugar or salt.',
  },
  3: {
    title: 'Processed food',
    meaning: 'A simple food with salt, sugar or oil added, such as cheese, bread, pickles or salted nuts.',
  },
  4: {
    title: 'Ultra-processed',
    meaning:
      'Made largely from industrial ingredients and additives (flavourings, colours, emulsifiers, syrups) ' +
      'that you would not use in a home kitchen.',
  },
}

export const NUTRISCORE: Record<NutriGrade, string> = {
  a: 'Among the healthiest choices in its kind.',
  b: 'A fairly healthy choice.',
  c: 'Middle of the scale.',
  d: 'Less healthy: best eaten occasionally.',
  e: 'Least healthy end of the scale: best eaten occasionally and in small amounts.',
}

export const NOT_FOOD_PREFIX = 'this does not look like a food ingredient list'

/** Model probability in words. Thresholds are for display only. */
export function certainty(confidence: number): string {
  if (confidence >= 0.9) return 'very sure'
  if (confidence >= 0.6) return 'fairly sure'
  return 'unsure'
}

export function shorten(text: string, limit = 60): string {
  const clean = text.split(/\s+/).join(' ').trim()
  if (clean.length <= limit) return clean
  return clean.slice(0, limit - 1).replace(/[ ,(]+$/, '') + '…'
}

// Notes written by the backend (src/labellens/explain/occlusion.py):
//   "'flavour' is a NOVA 4 ultra-processing marker in Open Food Facts' rules"
//   "e322: antioxidant, emulsifier (lecithins); e471: emulsifier"
const MARKER_NOTE = /^'(?<phrase>[^']+)' is a NOVA (?<group>\d) /
const ADDITIVE_NOTE = /(?<code>e\d{3,4}[a-z]?): (?<what>[^;(]+?)(?: \((?<name>[^)]+)\))?(?:;|$)/g

/** A backend note rewritten for a general reader. */
export function plainNote(note: string | null): string | null {
  if (!note) return null
  const marker = MARKER_NOTE.exec(note)
  if (marker?.groups) {
    const kind = marker.groups.group === '4' ? 'a typical ultra-processed ingredient' : 'a typical processed-food ingredient'
    return `contains '${marker.groups.phrase}', ${kind}`
  }
  const parts = [...note.matchAll(ADDITIVE_NOTE)].map((m) => {
    const g = m.groups!
    return `additive ${g.code.toUpperCase()}${g.name ? ` (${g.name})` : ''}: ${g.what.trim()}`
  })
  return parts.length > 0 ? parts.join('; ') : note
}

export interface Reason {
  ingredient: string
  why: string
}

/** The ingredients that pushed the model hardest towards its NOVA verdict (the API sends them ranked). */
export function topReasons(result: AnalyzeResponse, k = 3): Reason[] {
  return result.ingredients
    .filter((i) => (i.influence ?? 0) > 0)
    .slice(0, k)
    .map((i) => ({ ingredient: shorten(i.text), why: plainNote(i.note) ?? 'pushed the model towards this verdict' }))
}

/** Additives and ultra-processing ingredients named on the label, from the
 * Open Food Facts taxonomy notes (independent of the model's verdict). */
export function flaggedIngredients(result: AnalyzeResponse): string[] {
  const found: string[] = []
  for (const item of result.ingredients) {
    const note = item.note ?? ''
    const marker = MARKER_NOTE.exec(note)
    if (marker?.groups && marker.groups.group === '4') found.push(marker.groups.phrase)
    for (const m of note.matchAll(ADDITIVE_NOTE)) {
      const g = m.groups!
      found.push(g.code.toUpperCase() + (g.name ? ` ${g.name}` : ''))
    }
  }
  const seen = new Set<string>()
  return found.filter((f) => {
    const key = f.toLowerCase()
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

/** Ingredients back in label order (the API sends them ranked by influence).
 * An ingredient listed twice ("palm oil" in the list and in a topping) gets
 * each of its own positions, not the first one twice. */
export function labelOrder(result: AnalyzeResponse): IngredientInfluence[] {
  const text = result.ingredients_text
  const taken = new Set<number>()
  const position = (item: IngredientInfluence): number => {
    let start = text.indexOf(item.text)
    while (start !== -1 && taken.has(start)) start = text.indexOf(item.text, start + 1)
    if (start === -1) return text.length
    taken.add(start)
    return start
  }
  return result.ingredients
    .map((item) => ({ item, at: position(item) }))
    .sort((a, b) => a.at - b.at)
    .map(({ item }) => item)
}

/** Starter questions for "Ask about this label", built from this result. */
export function suggestedQuestions(result: AnalyzeResponse): string[] {
  const questions: string[] = []
  if (result.nova) questions.push(`Why is this NOVA ${result.nova.group}?`)
  const additive = flaggedIngredients(result).find((f) => /^E\d/.test(f))
  if (additive) questions.push(`What is ${additive.split(' ')[0]}?`)
  questions.push('How much sugar does it have?', 'Is this okay to eat every day?')
  return questions
}

/** "just now", "12 min ago", "today, 4:05 pm", "2 Dec 2026, 4:05 pm" (in the visitor's own locale). */
export function formatWhen(iso: string, now = new Date()): string {
  const when = new Date(iso)
  const minutes = Math.round((now.getTime() - when.getTime()) / 60_000)
  if (minutes < 1) return 'just now'
  if (minutes < 60) return `${minutes} min ago`
  const time = when.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })
  if (when.toDateString() === now.toDateString()) return `today, ${time}`
  return when.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' }) + `, ${time}`
}

/** Background colour for an ingredient: red pushed towards the verdict, blue
 * pulled away; stronger colour = more influence, relative to the strongest item. */
export function influenceColour(value: number | null, strongest: number): string {
  const v = value ?? 0
  const alpha = strongest > 0 ? Math.min(Math.abs(v) / strongest, 1) * 0.55 : 0
  return v > 0 ? `rgba(198, 40, 40, ${alpha.toFixed(2)})` : `rgba(21, 101, 192, ${alpha.toFixed(2)})`
}
