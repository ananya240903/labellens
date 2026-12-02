import { useState, type FormEvent } from 'react'

interface Props {
  onSubmit: (text: string) => void
  disabled: boolean
}

export function TextInput({ onSubmit, disabled }: Props) {
  const [text, setText] = useState('')

  function submit(event: FormEvent) {
    event.preventDefault()
    if (text.trim()) onSubmit(text)
  }

  return (
    <form onSubmit={submit} className="text-input">
      <label htmlFor="ingredients-text">Ingredient list</label>
      <textarea
        id="ingredients-text"
        rows={4}
        maxLength={5000}
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Wheat flour, sugar, palm oil, emulsifier (INS 322)…"
      />
      <button type="submit" className="primary" disabled={disabled || !text.trim()}>
        Analyse
      </button>
    </form>
  )
}
