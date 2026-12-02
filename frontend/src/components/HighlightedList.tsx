// The ingredient list in label order, each item shaded by how strongly it
// pushed the NOVA verdict. Tapping an item shows its note: hover tooltips do
// not exist on phones, where most people will use this.

import { useState } from 'react'

import { influenceColour, labelOrder, plainNote } from '../presentation'
import type { AnalyzeResponse, IngredientInfluence } from '../types'

export function HighlightedList({ result }: { result: AnalyzeResponse }) {
  const [selected, setSelected] = useState<number | null>(null)
  const items = labelOrder(result)
  const strongest = Math.max(0, ...items.map((i) => Math.abs(i.influence ?? 0)))
  const chosen: IngredientInfluence | null = selected === null ? null : items[selected]

  return (
    <div>
      <p className="ingredient-list">
        {items.map((item, index) => {
          const toggle = () => setSelected(selected === index ? null : index)
          return (
            <span key={index}>
              {/* An inline element acting as a button: a real <button> cannot
                  wrap across lines like text, so long ingredients would become
                  full-width blocks. role, tabIndex and the key handler give it
                  the keyboard and screen-reader behaviour of a button. */}
              <span
                role="button"
                tabIndex={0}
                className={`ingredient${selected === index ? ' selected' : ''}`}
                style={{ background: influenceColour(item.influence, strongest) }}
                aria-pressed={selected === index}
                onClick={toggle}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    toggle()
                  }
                }}
              >
                {item.text}
              </span>
              {index < items.length - 1 && ', '}
            </span>
          )
        })}
      </p>
      <p className="muted small">
        <span className="swatch red" /> pushed the model towards its verdict · <span className="swatch blue" /> pulled away
        from it · tap an ingredient for details
      </p>
      {chosen && (
        <div className="note-box" aria-live="polite">
          <strong>{chosen.text}</strong>
          <p>{plainNote(chosen.note) ?? 'No additive or processing note for this ingredient.'}</p>
          {chosen.influence !== null && (
            <p className="muted small">
              Influence on the verdict: {chosen.influence > 0 ? '+' : ''}
              {chosen.influence.toFixed(2)} (how much less sure the model gets without it)
            </p>
          )}
        </div>
      )}
    </div>
  )
}
