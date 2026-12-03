// Shapes of the API's JSON, mirroring the Pydantic models in
// src/labellens/api/schemas.py. If the backend changes, change these too.

export interface NovaVerdict {
  group: 1 | 2 | 3 | 4
  confidence: number
  probabilities: Record<string, number>
}

export type NutriGrade = 'a' | 'b' | 'c' | 'd' | 'e'

export interface NutriscoreVerdict {
  grade: NutriGrade
  confidence: number
  probabilities: Record<string, number>
}

export interface IngredientInfluence {
  text: string
  /** Drop in the NOVA verdict's log-odds when this item is removed; positive = pushed towards it. */
  influence: number | null
  nutriscore_influence: number | null
  note: string | null
}

export interface OcrInfo {
  engine: string | null
  confidence: number | null
  header_found: boolean
}

export interface AnalyzeResponse {
  status: 'ok' | 'could_not_read'
  reason: string | null
  ingredients_text: string
  nova: NovaVerdict | null
  nutriscore: NutriscoreVerdict | null
  ingredients: IngredientInfluence[]
  ocr: OcrInfo | null
  food_score: number | null
  timings_ms: Record<string, number>
  /** Id in this browser's scan history; null if the result was not saved. */
  scan_id: string | null
  disclaimer: string
}

// --- scan history ---------------------------------------------------------------

export interface ScanSummary {
  id: string
  created_at: string // ISO 8601 with timezone
  kind: 'photo' | 'text'
  name: string | null
  status: 'ok' | 'could_not_read'
  nova_group: 1 | 2 | 3 | 4 | null
  nutriscore_grade: NutriGrade | null
  preview: string
}

export interface ScanPage {
  items: ScanSummary[]
  total: number
  limit: number
  offset: number
}

export interface ScanDetail extends ScanSummary {
  result: AnalyzeResponse
}

// --- ask about this label -----------------------------------------------------------

export interface Citation {
  id: number
  kind: string
  text: string
}

export interface AskResponse {
  question: string
  answer: string
  /** False when the facts LabelLens has cannot answer the question. */
  answerable: boolean
  citations: Citation[]
  warnings: string[]
  model: string
  seconds: number
  disclaimer: string
}

export interface Health {
  status: 'ok'
  model: string
  ocr_engine: string
  ask_available: boolean
}
