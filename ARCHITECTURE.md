# LabelLens — Architecture

Working name: **LabelLens**. Photograph the back of a food packet, get a verdict on
how processed and how nutritious it is, and see which ingredients drove the verdict.

## 1. What the system does

Input: a photo of an ingredient label (or pasted ingredient text).

Output:

- **Processing level** — NOVA group 1–4 (4 = ultra-processed).
- **Nutrition grade** — Nutri-Score A–E, estimated from ingredients alone.
- **Why** — the ingredients that pushed the verdict up, ranked by influence.
- **Confidence** — and an explicit "can't read this label" response when OCR or the
  model is unsure.

## 2. The design decision everything else follows from

Open Food Facts (OFF) does **not** have human-assigned NOVA labels. OFF computes the
NOVA group with a rule-based algorithm over its parsed ingredient and additive
taxonomies. Nutri-Score is likewise computed, from the nutrition table.

Consequences:

| Target | How OFF produces it | What our model is really learning |
|---|---|---|
| NOVA group | Rules over *parsed* ingredients + additives | A distillation of those rules that works on **raw, noisy, unparsed text** (OCR output, mixed languages, typos) where OFF's parser fails |
| Nutri-Score | Formula over the *nutrition table* | A genuine prediction: nutrition grade from the **ingredient list only**, which the formula cannot do |

So a high score on an OFF hold-out set proves little for NOVA (the model has
re-learned a rule). The claims that matter, and the ones the README must lead with:

1. **Robustness** — accuracy on OCR'd text vs clean text, vs the rule-based
   baseline run on the same OCR'd text.
2. **Real-photo test set** — ~100 photos of real packets with labels checked by hand.
3. **Nutri-Score from ingredients** — the non-trivial prediction task.

This framing is the honest one and it is also the stronger interview story.

## 3. Pipeline

```mermaid
flowchart LR
    A[Label photo] --> B[OCR]
    B --> C[Ingredient section extractor]
    T[Pasted text] --> C
    C --> D[Normaliser]
    D --> E[Multi-task classifier]
    E --> F[NOVA 1-4]
    E --> G[Nutri-Score A-E]
    D --> H[Occlusion explainer]
    E --> H
    H --> I[Ranked ingredients]
    F --> J[API response]
    G --> J
    I --> J
    J --> K[Web UI]
```

Training side:

```mermaid
flowchart LR
    O[OFF food.parquet on Hugging Face] --> P[DuckDB filter + column projection]
    P --> Q[Clean, dedupe, split]
    Q --> R[OCR-noise augmentation]
    R --> S[Fine-tune encoder]
    Q --> U[Baselines]
    S --> V[Evaluation harness]
    U --> V
    W[Real-photo test set] --> V
    V --> X[results/*.json + report]
```

## 4. Components

### 4.1 Data (`src/labellens/data/`)

- **Source:** `openfoodfacts/product-database` on Hugging Face, file `food.parquet`
  (~6.4 GB). Do **not** download it whole. Query it remotely with DuckDB and project
  only the needed columns.
- **Licence:** database under ODbL, contents under DbCL. Attribute OFF in the README;
  any redistributed derived dataset must stay ODbL.
- **Expected columns (unverified — inspect the schema first):** product code,
  ingredients text (per-language), NOVA group, Nutri-Score grade, additives tags,
  countries tags, brands, categories, labels tags (front-of-pack claims).
- **Filters:** has English ingredient text of ≥ 3 ingredients; has a NOVA group; has a
  valid Nutri-Score grade (a–e, not "unknown"/"not-applicable"); drop exact and
  near-duplicate ingredient strings.
- **Splits:** train/val/test = 80/10/10, **grouped by brand** so one brand's
  near-identical products do not leak across splits. Plus a separate **India slice**
  (products sold in India) reported on its own.
- **Size target:** 150k–300k products after filtering is plenty; subsample if larger,
  stratified by NOVA × Nutri-Score.

### 4.2 OCR-noise augmentation (`data/augment.py`)

Training on clean database text and serving on OCR output is the main
train/serve mismatch. Close it by corrupting a share of training strings:

- character confusions typical of OCR (`l`↔`1`, `O`↔`0`, `rn`↔`m`)
- dropped/merged spaces, broken line wraps, lost commas
- truncated lists, stray text from neighbouring label sections
- case changes, percentage and E-number formatting variants (`E-322`, `INS 322`, `e322`)

Indian packets use **INS numbers** where European ones use E-numbers; the normaliser
maps both to one form.

### 4.3 Models (`src/labellens/models/`)

| # | Model | Purpose |
|---|---|---|
| B0 | Majority class | Floor |
| B1 | TF-IDF + logistic regression | Cheap strong baseline |
| B2 | Rule baseline: additive/marker lookup from OFF taxonomies on raw text | Shows where rules break on noisy text |
| B3 | Zero-shot LLM on a 500-item subset | "Why not just call an LLM?" answer, with cost and latency |
| **M1** | **Fine-tuned encoder, two heads** (NOVA 4-way, Nutri-Score 5-way) | Main model |
| M2 (stretch) | QLoRA-tuned small LLM producing verdict + explanation | Only if M1 is done and evaluated |

M1 details:

- Backbone: `microsoft/deberta-v3-small` first; `xlm-roberta-base` as an ablation
  for mixed-language labels.
- Loss: sum of two cross-entropies; class-weighted or focal for the rare classes.
  Nutri-Score is ordinal, so also report an ordinal-aware variant as an ablation.
- Max length 256 tokens; ingredient lists are short.
- Trains on a free Colab T4 in well under an hour per run.
- Export to ONNX (optionally int8-quantised) for CPU serving.

### 4.4 OCR and extraction (`src/labellens/ocr/`)

- Engines behind one interface: PaddleOCR (default), Tesseract and EasyOCR as
  comparisons. Report character error rate of each on the real-photo set.
- **Section extractor:** find the span starting at "Ingredients" / "सामग्री" and
  ending at the next section header ("Nutritional information", "Allergen",
  "Storage", "Mfd by"). Regex first; fall back to the whole text.
- **Quality gate:** if OCR confidence or extracted length is below threshold, return
  "could not read label" and ask for a retake. Never guess from garbage.

### 4.5 Explanation (`src/labellens/explain/`)

Occlusion attribution at the ingredient level: remove one ingredient at a time,
re-run the classifier, record the drop in the predicted class probability, rank.
It is simple, model-agnostic, and faithful to what the model does. Cross-reference
each top ingredient with the OFF additives taxonomy to attach a plain-language
note ("emulsifier", "flavour enhancer").

### 4.6 Serving (`src/labellens/api/`, `app/`)

- **FastAPI**: `POST /analyze` (text), `POST /scan` (image), `GET /health`.
- **UI**: Streamlit with camera input, so it works from a phone browser. Shows the
  verdict, the highlighted ingredient list, and the confidence.
- **Docker**: one image, CPU-only, ONNX runtime.
- Target latency: < 300 ms for `/analyze`, < 3 s for `/scan` on a laptop CPU.

Response shape:

```json
{
  "nova": {"group": 4, "confidence": 0.93},
  "nutriscore": {"grade": "d", "confidence": 0.61},
  "ingredients": [
    {"text": "maltodextrin", "influence": 0.31, "note": "refined starch filler"},
    {"text": "INS 322", "influence": 0.18, "note": "emulsifier (lecithin)"}
  ],
  "ocr": {"engine": "paddle", "confidence": 0.88},
  "status": "ok"
}
```

## 5. Evaluation plan

All numbers are written by code to `results/*.json`; the README table is generated
from those files, never typed by hand.

| Evaluation | Metric | Why it matters |
|---|---|---|
| OFF hold-out (clean text) | Macro-F1, per-class F1, confusion matrix | Sanity check only |
| OFF hold-out with synthetic OCR noise | Macro-F1 drop, M1 vs B1 vs B2 | The robustness claim |
| India slice | Macro-F1 | Does it transfer to local products |
| Nutri-Score | Macro-F1, quadratic-weighted kappa, within-one-grade accuracy | Ordinal task |
| **Real-photo set (~100 packets)** | End-to-end accuracy, OCR CER per engine | The headline result |
| Calibration | Expected calibration error, reliability plot | Confidence must mean something |
| Zero-shot LLM subset | Macro-F1, cost and latency per item | Baseline comparison |
| Ablations | Augmentation on/off, backbone, single- vs multi-task | Shows what helped |

### Real-photo test set

The one manual step, and deliberately small: ~100 photos of packets from home and a
local shop, across snacks, drinks, dairy, staples, and "health" products.

For each photo record: the image, hand-typed ingredient text (ground truth for OCR
error), NOVA group assigned by hand using the published NOVA criteria, and the
Nutri-Score from OFF if the barcode is listed (otherwise left blank). Products already
in the training split must be excluded by barcode.

## 6. Stretch goals (only after the core is evaluated)

1. **Claim checker** — read the front-of-pack claim ("no added sugar", "high
   protein") and flag ingredients that contradict it, using a sugar-alias list
   (maltodextrin, dextrose, fruit concentrate, invert syrup…).
2. **QLoRA small LLM** for natural-language explanations (M2).
3. **Hindi/regional-script labels.**

## 7. Risks

| Risk | Mitigation |
|---|---|
| NOVA labels are rule-derived, so hold-out scores flatter the model | Lead with noisy-text and real-photo results; state the limitation in the README |
| OFF labels are crowd-entered and noisy | Filter for completeness; hand-audit 100 random training rows and report the label error rate |
| OCR fails on curved, glossy, tiny-print packets | Quality gate + retake prompt; report failure rate honestly |
| Few Indian products in OFF | Report the India slice size; treat the real-photo set as the Indian evaluation |
| Health claims | UI states it is informational, not dietary or medical advice |
| Schema assumptions are wrong | Milestone 0 inspects the schema before any other code is written |
