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
  disclaimer: string
}
