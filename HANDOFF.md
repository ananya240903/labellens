# LabelLens — Handoff for Claude Code

Read `ARCHITECTURE.md` first. This file tells you what to build, in what order, and
what "done" means at each step.

## Context

- **Owner:** a final-year B.Tech student building a portfolio project for AI/ML
  roles. They must be able to explain every design choice in an interview, so prefer
  clear, conventional code over clever code, and leave short comments on *why*.
- **Goal:** a working demo plus an honest, reproducible evaluation. The evaluation
  matters more than the UI.
- **Machine:** Windows 11, PowerShell, **NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM**
  (checked with `nvidia-smi`, driver 566.07). Train the main encoder locally: use
  mixed precision, max length 256, batch size 16 for DeBERTa-v3-small and batch 8
  with gradient accumulation for XLM-R base; drop the batch size on out-of-memory.
  Colab T4 is the fallback, and is required for the QLoRA stretch goal (4 GB is too
  tight for a 3B model). Serving, OCR, and tests must still work on CPU.
- **Owner's stack:** Python, PyTorch, Hugging Face, FastAPI, Streamlit, Docker,
  Pandas. Stay inside it unless there is a strong reason.

## Ground rules

1. **Never invent a metric.** Every number in the README or a report must come from
   a file in `results/` written by code in this repo. If something has not been run,
   write "not yet run".
2. **Verify before assuming.** The Open Food Facts column names in the architecture
   doc are expectations, not facts. Milestone 0 checks them.
3. **Do not download the full 6.4 GB parquet.** Query it remotely with DuckDB and
   select only the needed columns. Cache the filtered result locally as parquet.
4. **Keep data out of git.** `data/`, `models/`, and photos are git-ignored. Commit
   code, configs, `results/*.json`, and small fixtures only.
5. **Fixed seeds, saved configs.** Every training or evaluation run writes its config
   and git commit hash next to its results.
6. **Small smoke path.** Every script accepts `--limit N` so the whole pipeline can
   be exercised on CPU in a few minutes.
7. **Ask the owner** before adding a paid API, a new large dependency, or anything
   that changes the evaluation design.
8. **Not medical advice.** The UI and README say the tool is informational.

## Repository layout

```
labellens/
  README.md
  ARCHITECTURE.md
  HANDOFF.md
  pyproject.toml
  configs/
    data.yaml
    train_deberta.yaml
  src/labellens/
    data/        schema.py  fetch.py  clean.py  split.py  augment.py
    models/      baselines.py  rules.py  encoder.py  export_onnx.py  llm_zero_shot.py
    ocr/         engines.py  extract.py
    explain/     occlusion.py
    eval/        metrics.py  run_eval.py  report.py
    api/         main.py  schemas.py
  app/           streamlit_app.py
  notebooks/     train_colab.ipynb
  tests/
  results/       (json written by code; committed)
  data/          (git-ignored)
  photos/        (git-ignored; real-photo test set)
  Dockerfile
```

## Milestones

Work in order. Stop at the end of each milestone and summarise for the owner what was
built, what the numbers are, and anything surprising.

### M0 — Schema check and project skeleton

- Create the package skeleton, `pyproject.toml`, `.gitignore`, pytest setup.
- `data/schema.py`: use DuckDB to `DESCRIBE` the remote `food.parquet` at
  `hf://datasets/openfoodfacts/product-database/food.parquet` and print the columns.
- Write the real column names and types to `results/schema.json`, and note how
  ingredient text is stored (it may be a list of per-language structs, not a string).
- Count rows that have ingredients + NOVA + a valid Nutri-Score, overall and for India.

**Done when:** `results/schema.json` exists and the owner has seen the row counts.
If the India count is under ~2,000, tell the owner before continuing.

### M1 — Dataset

- `fetch.py`: remote DuckDB query with column projection and filters → local parquet.
- `clean.py`: pick English ingredient text, normalise whitespace/case, unify E-number
  and INS-number forms, drop lists with < 3 ingredients, drop near-duplicates.
- `split.py`: 80/10/10 grouped by brand; separate India slice; stratified subsample
  to the size target.
- `augment.py`: OCR-noise functions, each individually testable.
- Write `results/dataset_card.json`: sizes, class distributions, India slice size.

**Done when:** tests pass for cleaning and augmentation; no brand appears in two
splits (asserted in a test); the dataset card is written.

### M2 — Baselines

- B0 majority, B1 TF-IDF + logistic regression, B2 rule baseline using OFF additive
  taxonomy lookups on raw text.
- `eval/run_eval.py` evaluates any model on: clean test, noised test, India slice.

**Done when:** `results/baselines.json` holds macro-F1 and per-class F1 for both
tasks on all three test conditions.

### M3 — Main model

- `models/encoder.py`: DeBERTa-v3-small with two classification heads.
- `notebooks/train_colab.ipynb`: thin notebook that installs the package and calls
  the same training code; saves checkpoints and metrics to Google Drive.
- Runs: (a) no augmentation, (b) with augmentation, (c) XLM-R backbone,
  (d) single-task NOVA only.
- `export_onnx.py`: export and verify the ONNX outputs match PyTorch within tolerance.

**Done when:** results are in `results/encoder_*.json` and the ONNX parity test
passes. First install a CUDA build of PyTorch and confirm
`torch.cuda.is_available()`. Verify the loop with `--limit 200`, then run the full
training locally in the background and log GPU memory use. Keep the Colab notebook
as a fallback that calls the same training code.

### M4 — OCR and extraction

- `ocr/engines.py`: one interface, PaddleOCR default, Tesseract and EasyOCR optional.
- `ocr/extract.py`: ingredient-section extractor with the quality gate.
- Unit tests with 5–10 fixture images and messy-text fixtures.

**Done when:** `labellens scan path/to/photo.jpg` prints extracted ingredients, or a
clear "could not read label".

### M5 — Real-photo evaluation (needs the owner)

- Give the owner a template `photos/labels.csv` (columns: file, barcode,
  typed_ingredients, nova_manual, nutriscore_off, category, notes) and a one-page
  guide to assigning NOVA by hand.
- Script that excludes any barcode present in the training split.
- End-to-end evaluation: OCR character error rate per engine, final accuracy for
  M1 vs B1 vs B2.

**Done when:** `results/real_photos.json` exists. Until the owner supplies photos,
build and test everything against the fixtures and mark the result "not yet run".

### M6 — Explanation, API, UI, Docker

- `explain/occlusion.py` with a test that removing the top-ranked ingredient lowers
  the predicted class probability.
- FastAPI endpoints per the architecture doc, with request/response schemas and tests.
- Streamlit app with camera input and highlighted ingredients.
- Dockerfile, CPU-only, ONNX runtime. Measure and record latency in
  `results/latency.json`.

**Done when:** `docker run` serves the app and a photo scanned from a phone browser
returns a verdict.

### M7 — Zero-shot LLM baseline and report

- `llm_zero_shot.py` behind a provider-neutral interface; model and key come from
  environment variables. Run on a fixed 500-item subset and cache responses on disk.
  **Ask the owner which provider and budget before running.**
- `eval/report.py` generates the README results table and plots (confusion matrices,
  reliability diagram, clean-vs-noisy bar chart) from `results/`.
- README: problem, demo GIF, architecture diagram, results table, the limitation that
  NOVA labels are rule-derived, a label-noise audit, attribution to Open Food Facts.

**Done when:** a fresh clone can reproduce the README table with documented commands.

### Stretch (only after M7)

Claim checker; QLoRA small-LLM explanations; Hindi-script labels. See
`ARCHITECTURE.md` section 6.

## Things the owner must do themselves

- Run the Colab training notebook (M3).
- Photograph ~100 packets and fill in the CSV (M5). This is the only manual data work.
- Hand-audit 100 random training rows for label errors (15–20 minutes; M7).
- Choose the LLM provider and budget for the zero-shot baseline (M7).

## Open questions to resolve in M0

1. Exact column names and the structure of the ingredient-text field.
2. How many products pass the filters, and how many are sold in India.
3. Whether Nutri-Score values include placeholder grades that need excluding.
4. Whether the taxonomy files needed for the rule baseline (B2) are easy to fetch
   from the `openfoodfacts-server` repository; if not, propose a simpler B2.

## Resume bullets this project should end up supporting

Fill the brackets only from `results/`:

- Fine-tuned a **multi-task DeBERTa** model on **[N]k Open Food Facts products** to
  predict food processing level and nutrition grade from ingredient text, reaching
  **[X] macro-F1** vs **[Y]** for a zero-shot LLM.
- Added **OCR-noise augmentation**, cutting the accuracy drop on scanned labels from
  **[A] to [B] points**; validated end-to-end on **[N] hand-labelled packet photos**.
- Shipped as a **FastAPI + Streamlit** app with **ONNX** CPU inference at **[X] ms**
  and per-ingredient explanations via occlusion attribution.
