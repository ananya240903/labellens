// Choose or take a photo. On a phone, `capture="environment"` offers the back
// camera directly; on a computer the same button opens a file picker, and a
// photo can also be dragged onto the box.

import { useRef, useState, type DragEvent } from 'react'

interface Props {
  onPhoto: (file: File) => void
  disabled: boolean
}

export function PhotoInput({ onPhoto, disabled }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [warning, setWarning] = useState<string | null>(null)

  function accept(file: File | undefined) {
    if (!file) return
    if (!file.type.startsWith('image/')) {
      setWarning('That file is not an image. Please choose a photo of the label.')
      return
    }
    setWarning(null)
    onPhoto(file)
  }

  function onDrop(event: DragEvent) {
    event.preventDefault() // otherwise the browser opens the file itself
    setDragging(false)
    if (!disabled) accept(event.dataTransfer.files[0])
  }

  return (
    <div
      className={`dropzone${dragging ? ' dragging' : ''}`}
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
    >
      <button type="button" className="primary" onClick={() => input.current?.click()} disabled={disabled}>
        Take or choose a photo
      </button>
      <p className="muted small">of the ingredient list · or drop an image here</p>
      <input
        ref={input}
        type="file"
        accept="image/*"
        capture="environment"
        hidden
        data-testid="photo-input"
        onChange={(e) => {
          accept(e.target.files?.[0])
          e.target.value = '' // so choosing the same photo again still triggers a change
        }}
      />
      {warning && (
        <p className="warning-text" role="alert">
          {warning}
        </p>
      )}
      <p className="muted small tip">Tip: lay the packet flat, avoid glare, and fill the frame with the ingredients.</p>
    </div>
  )
}
