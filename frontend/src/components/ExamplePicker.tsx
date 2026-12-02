import { EXAMPLES, type Example } from '../examples'

interface Props {
  onPick: (example: Example) => void
  disabled: boolean
}

export function ExamplePicker({ onPick, disabled }: Props) {
  return (
    <section className="examples" aria-label="Examples">
      <p className="muted">No packet handy? Try an example:</p>
      <div className="chip-row">
        {EXAMPLES.map((example) => (
          <button key={example.label} type="button" className="chip" onClick={() => onPick(example)} disabled={disabled}>
            {example.label}
          </button>
        ))}
      </div>
    </section>
  )
}
