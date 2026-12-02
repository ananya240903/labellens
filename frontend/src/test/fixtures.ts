import type { AnalyzeResponse } from '../types'

export function okResult(overrides: Partial<AnalyzeResponse> = {}): AnalyzeResponse {
  return {
    status: 'ok',
    reason: null,
    ingredients_text: 'palm oil, sugar, topping [palm oil, colour (e102)], flavouring',
    nova: { group: 4, confidence: 0.97, probabilities: { '1': 0.01, '2': 0.01, '3': 0.01, '4': 0.97 } },
    nutriscore: { grade: 'e', confidence: 0.8, probabilities: { a: 0.05, b: 0.05, c: 0.05, d: 0.05, e: 0.8 } },
    ingredients: [
      {
        text: 'flavouring',
        influence: 0.9,
        nutriscore_influence: 0,
        note: "'flavouring' is a NOVA 4 ultra-processing marker in Open Food Facts' rules",
      },
      { text: 'palm oil', influence: 0.2, nutriscore_influence: 0, note: null },
      { text: 'topping [palm oil', influence: 0.1, nutriscore_influence: 0, note: null },
      { text: 'colour (e102)]', influence: 0.05, nutriscore_influence: 0, note: 'e102: colour (tartrazine)' },
      {
        text: 'sugar',
        influence: -0.3,
        nutriscore_influence: 0,
        note: "'sugar' is a NOVA 3 processed-food marker in Open Food Facts' rules",
      },
      { text: 'palm oil', influence: 0, nutriscore_influence: 0, note: null },
    ],
    ocr: null,
    food_score: 1,
    timings_ms: { model: 120 },
    scan_id: null,
    disclaimer: 'Informational only.',
    ...overrides,
  }
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}
