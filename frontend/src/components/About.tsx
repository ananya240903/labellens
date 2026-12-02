const REPO_URL = 'https://github.com/ananya240903/labellens'

export function About() {
  return (
    <details className="about">
      <summary>About LabelLens: how it works and its limits</summary>
      <p>
        LabelLens reads the ingredient list on a food packet and estimates two things: how processed the food is (the
        NOVA scale, 1–4) and its nutrition grade (Nutri-Score, A–E).
      </p>
      <h4>How it works</h4>
      <ol>
        <li>OCR reads the text in the photo.</li>
        <li>The ingredient list is found, checked to really be food, and cleaned up.</li>
        <li>A fine-tuned language model (DeBERTa-v3-small) predicts both scores.</li>
        <li>Each ingredient is removed in turn to see how much it mattered.</li>
      </ol>
      <h4>Limits</h4>
      <ul>
        <li>
          These are estimates. The model makes mistakes: for example, it calls plain whole wheat flour "processed".
        </li>
        <li>The Nutri-Score is rough without the nutrition table.</li>
        <li>Blurry, curved or glossy photos may not be readable.</li>
      </ul>
      <p>
        Accuracy, tests and code:{' '}
        <a href={REPO_URL} target="_blank" rel="noreferrer">
          GitHub
        </a>
      </p>
    </details>
  )
}
