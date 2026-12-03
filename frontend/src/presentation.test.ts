import { describe, expect, it } from 'vitest'

import {
  certainty,
  flaggedIngredients,
  influenceColour,
  labelOrder,
  plainNote,
  shorten,
  suggestedQuestions,
  topReasons,
} from './presentation'
import { okResult } from './test/fixtures'

describe('presentation helpers', () => {
  it('rewrites backend notes in plain language', () => {
    expect(plainNote('e322: antioxidant, emulsifier (lecithins)')).toBe('additive E322 (lecithins): antioxidant, emulsifier')
    expect(plainNote("'flavour' is a NOVA 4 ultra-processing marker in Open Food Facts' rules")).toBe(
      "contains 'flavour', a typical ultra-processed ingredient",
    )
    expect(plainNote(null)).toBeNull()
  })

  it('takes only ingredients that pushed towards the verdict, in rank order', () => {
    const reasons = topReasons(okResult())
    expect(reasons.map((r) => r.ingredient)).toEqual(['flavouring', 'palm oil', 'topping [palm oil'])
    expect(reasons[1].why).toBe('pushed the model towards this verdict')
  })

  it('flags additives and NOVA 4 markers but not NOVA 3 ones', () => {
    expect(flaggedIngredients(okResult())).toEqual(['flavouring', 'E102 tartrazine'])
  })

  it('puts a repeated ingredient at each of its own positions', () => {
    expect(labelOrder(okResult()).map((i) => i.text)).toEqual([
      'palm oil',
      'sugar',
      'topping [palm oil',
      'palm oil',
      'colour (e102)]',
      'flavouring',
    ])
  })

  it('suggests questions from the result', () => {
    expect(suggestedQuestions(okResult())).toEqual([
      'Why is this NOVA 4?',
      'What is E102?',
      'How much sugar does it have?',
      'Is this okay to eat every day?',
    ])
  })

  it('describes certainty in words', () => {
    expect([0.95, 0.7, 0.4].map(certainty)).toEqual(['very sure', 'fairly sure', 'unsure'])
  })

  it('shortens long ingredient text', () => {
    expect(shorten('x'.repeat(100), 20)).toHaveLength(20)
    expect(shorten('x'.repeat(100), 20).endsWith('…')).toBe(true)
  })

  it('colours by direction and strength', () => {
    expect(influenceColour(1, 1)).toBe('rgba(198, 40, 40, 0.55)')
    expect(influenceColour(-0.5, 1)).toBe('rgba(21, 101, 192, 0.28)')
    expect(influenceColour(null, 0)).toBe('rgba(21, 101, 192, 0.00)')
  })
})
