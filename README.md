# LabelLens

[![CI](https://github.com/ananya240903/labellens/actions/workflows/ci.yml/badge.svg)](https://github.com/ananya240903/labellens/actions/workflows/ci.yml)

**Photograph the ingredient list on a food packet. LabelLens tells you how
processed the food is (NOVA group 1–4), estimates its Nutri-Score (A–E), shows
which ingredients drove the verdict, and answers questions about the label.**

![LabelLens demo: a phone photo of a packet is read, classified as NOVA 4 with the ingredients that drove it, then a question is answered with the facts it used](docs/demo.gif)

_The real app on a phone photo of a packet, recorded with `tools/make_demo_gif.py`.
Nothing is mocked: the OCR, model, explanation and LLM answer are real output.
OCR also picked up some text from the packet's side panel ("201301", "ner care"),
and the verdict holds anyway._

> **Informational only.** LabelLens is a student project, not dietary or medical advice.

## At a glance

| | |
|---|---|
| **What it does** | Photo or pasted text → OCR → ingredient list → NOVA group and Nutri-Score, with the ingredients that pushed the model towards its verdict, and grounded answers to questions about the label |
| **Main model** | DeBERTa-v3-small with two classification heads, fine-tuned on 221,269 Open Food Facts products, trained on OCR-like noisy text, served with ONNX Runtime on CPU (no PyTorch at serving time) |
| **Key results** | NOVA macro-F1 **0.847** on 28,020 products from unseen brands (word TF-IDF 0.775, Open Food Facts' own rules on raw text 0.642); only a **3.1-point** drop on OCR-noised text (10.5 without noise training); **79.7%** NOVA accuracy from photo to verdict on 64 held-out Indian label images |
| **LLM** | A local open-source model (Qwen3 4B via Ollama) answers questions using only facts from the scan, with checked citations; 21/21 on its evaluation, including planted prompt-injection text |
| **Stack** | Python · PyTorch · Hugging Face · ONNX Runtime · RapidOCR · FastAPI · Pydantic · SQLAlchemy · React 19 · TypeScript · Vite · Vitest · Docker · GitHub Actions |
| **Tests** | 281 Python tests and 43 front-end tests, run in CI on every push |

## Why this is harder than it looks

Open Food Facts (OFF) has hundreds of thousands of products with an ingredient
list, a NOVA group and a Nutri-Score, but **neither label is assigned by a person**:

- OFF computes **NOVA** with rules over its *parsed* ingredient taxonomy. A model
  trained on those labels can simply re-learn the rules, so a high score on OFF's
  own test split proves little. What the rules cannot do is read raw, noisy,
  unparsed text, such as OCR output from a phone photo. That is where this
  project makes its claims: robustness to OCR noise, and accuracy on real label
  photos labelled by hand.
- OFF computes **Nutri-Score** from the nutrition table. Predicting it from the
  ingredient list alone is a genuine prediction task, and a hard one.

So the results lead with robustness and real photos, the test split is grouped
by brand so the model never sees a test product's siblings, and a blind audit
estimates how often OFF's NOVA labels are wrong.

## Features

- **Photo or text input.** Phone photos are resized and rotated in the browser, read with RapidOCR, and the ingredient section is cut out of everything else on the label.
- **Refuses rather than guesses.** A quality gate asks for a retake when the OCR is unsure or finds too little text, and a food-text check rejects things that are not ingredient lists (a photo of a slide no longer gets "NOVA 1").
- **Explained verdicts.** Each ingredient is removed in turn and the drop in the model's log-odds is its influence; additives and ultra-processing markers get plain-language notes from the Open Food Facts taxonomies.
- **Ask about this label.** Questions are answered by a local LLM from that scan's facts only; each answer lists the facts it used, and the model says when it does not know.
- **Scan history without accounts.** Results are saved per browser (anonymous id), with rename, delete and paging.
- **Production basics.** Typed API with OpenAPI docs, per-client rate limiting, JSON request logs with request ids, a CPU-only Docker image, CI.

## How it works

```mermaid
flowchart LR
    A[Label photo] --> B[OCR: RapidOCR]
    B --> C[Ingredient-section extractor + quality gate]
    T[Pasted text] --> D
    C --> D[Food-text check + normaliser]
    D --> E[DeBERTa-v3-small, two heads, ONNX]
    E --> F[NOVA 1-4 and Nutri-Score A-E]
    E --> H[Occlusion explainer]
    F --> J[FastAPI]
    H --> J
    J --> K[React web app]
    J --> S[(Scan history: SQLAlchemy)]
    J --> L[Ask: local LLM, Ollama]
```

| Step | What happens | Code |
|---|---|---|
| Data | DuckDB reads 12 of 111 columns from the 6.4 GB OFF parquet; English lists are cleaned, de-duplicated and split 80/10/10 **by brand**; all India-sold products are held out | `src/labellens/data/` |
| Training | Two-head DeBERTa-v3-small; half of the training strings get OCR-like noise each time they are seen; mixed precision and token-budget batches fit a 4 GB laptop GPU (2.2 h) | `src/labellens/models/encoder.py` |
| Serving model | Exported to ONNX (parity check: identical predictions); runs with `onnxruntime` + `tokenizers` only | `src/labellens/models/onnx_predictor.py` |
| OCR | Three engines behind one interface; RapidOCR chosen by measurement (as accurate as PaddleOCR, ~17× faster on CPU) | `src/labellens/ocr/` |
| Explanation | Occlusion in log-odds, plus OFF taxonomy notes | `src/labellens/explain/occlusion.py` |
| API | FastAPI app factory, Pydantic schemas, SQLAlchemy history, token-bucket rate limit, request logs | `src/labellens/api/` |
| Web app | React + TypeScript (Vite), served by FastAPI at `/` | `frontend/` |

The full design and its reasoning are in [ARCHITECTURE.md](ARCHITECTURE.md); the
build plan and milestones (M0–M7) are in [HANDOFF.md](HANDOFF.md).

## Quick start

The trained model (`models/encoder_aug/`, about 570 MB) is **not in git**:
it is produced by the training step in [Reproducing the results](#reproducing-the-results).
Everything else, including the test suite, works without it.

### Run the tests (no model needed)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,serve]"
.\.venv\Scripts\python.exe -m pytest -q -m "not ocr"

cd frontend
npm ci
npm test
```

Requires Python 3.10+ (CI uses 3.13) and Node.js 24. Commands are for Windows
PowerShell; on macOS or Linux use `.venv/bin/python` instead.

### Run the app with Docker (needs the model)

```powershell
docker build -t labellens .
docker run --rm -p 8000:8000 labellens
```

Open http://localhost:8000 for the web app and http://localhost:8000/docs for the
API. The image is CPU-only and builds the React app in a separate Node stage.
It does not include an LLM, so the "Ask" panel stays hidden.

### Run the app locally (needs the model)

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ocr,serve]"
cd frontend; npm ci; npm run build; cd ..
.\.venv\Scripts\uvicorn.exe labellens.api.main:app --host 0.0.0.0 --port 8000
```

- Web app: http://localhost:8000 · API docs: http://localhost:8000/docs
- From a phone on the same Wi-Fi: `http://<your-laptop-ip>:8000`
- For front-end work with instant reloads, run `npm run dev` in `frontend/` (http://localhost:5173); Vite forwards API calls to port 8000.
- To enable **Ask about this label**, install [Ollama](https://ollama.com), run `ollama pull qwen3:4b` (about 2.5 GB, once) and keep Ollama running. The app detects it automatically.

## Results

<!-- report:start -->
_Generated by `python -m labellens.eval.report` from `results/*.json`; do not edit by hand._

### OFF test split (M2, M3)

From `results/baselines.json` and `results/encoder_*.json`. Trained on 221,269 Open Food Facts products; tested on 28,020 held-out products (brands never seen in training), the same products with synthetic OCR noise (character error rate 6.1%), and 2,891 products sold in India. Macro-F1 averages the classes equally, so the rare NOVA groups 1 and 2 count as much as group 4.

| Model | NOVA clean | NOVA noisy | drop (pts) | NOVA India | Nutri-Score clean | Nutri-Score noisy | Nutri-Score India |
|---|---|---|---|---|---|---|---|
| B0 majority class | 0.219 | 0.219 | 0.0 | 0.218 | 0.106 | 0.106 | 0.144 |
| B1 word TF-IDF + logistic regression | 0.775 | 0.692 | 8.3 | 0.658 | 0.553 | 0.519 | 0.376 |
| B1c character TF-IDF + logistic regression | 0.718 | 0.656 | 6.2 | 0.634 | 0.514 | 0.489 | 0.358 |
| B2 OFF taxonomy rules on raw text | 0.642 | 0.603 | 3.8 | 0.644 | — | — | — |
| **M1 encoder, OCR-noise augmentation (main model)** | 0.847 | 0.816 | 3.1 | 0.811 | 0.617 | 0.607 | 0.456 |
| M1 encoder, no augmentation | 0.866 | 0.760 | 10.5 | 0.804 | 0.622 | 0.594 | 0.451 |
| M1 encoder, NOVA head only | 0.841 | 0.799 | 4.2 | 0.837 | — | — | — |

OCR-noise augmentation cut the NOVA drop on noisy text from 10.5 to 3.1 points, at a cost of 1.9 points on clean text. On Nutri-Score (clean text) the main model's quadratic-weighted kappa is 0.789 and 92.0% of predictions are within one grade.

![Clean vs noisy](docs/figures/robustness.png)

![Confusion matrices](docs/figures/confusion.png)

### Zero-shot LLM baseline (M7)

From `results/llm_zero_shot.json`: 500 products from the test split, sampled with a fixed number per NOVA group (group 1: 125, group 2: 61, group 3: 125, group 4: 189), every model scored on exactly the same products. B3 is the open-source model qwen3:4b (4.0B parameters, Q4_K_M) run locally with Ollama on NVIDIA GeForce RTX 3050 Laptop GPU, given a description of NOVA and Nutri-Score but no examples and no training; API cost $0. Brackets: 95% bootstrap intervals.

| Model | NOVA clean | NOVA noisy | Nutri-Score clean | Nutri-Score noisy | time / product |
|---|---|---|---|---|---|
| M1 encoder (ONNX) | 0.884 [0.85–0.91] | 0.870 | 0.639 [0.60–0.68] | 0.626 | 29.1 ms |
| B1 word TF-IDF | 0.833 [0.79–0.87] | 0.777 | 0.545 [0.50–0.59] | 0.512 | 0.1 ms |
| B2 rules | 0.584 [0.56–0.61] | 0.574 | — | — | 0.1 ms |
| B3 qwen3:4b zero-shot | 0.484 [0.43–0.53] | 0.459 | 0.216 [0.18–0.25] | 0.225 | 3,065 ms |

The groups are balanced here, so compare macro-F1; accuracy on this subset is not the accuracy on the real class mix. Time is per product: batched CPU inference for M1/B1/B2, one GPU request for B3.

### Ask about this label (grounded LLM answers)

From `results/ask_eval.json`: 21 questions about 6 products, written before running the model (`configs/ask_eval.yaml`), answered by qwen3:4b (4.0B parameters) running locally. Checks are automatic; all questions and answers are in the results file.

| Question type | Passed | First run |
|---|---|---|
| Answerable from the facts (cites the right fact) | 8/8 | 8/8 |
| Not answerable (must say so) | 5/5 | 5/5 |
| Health question about a person (no advice, points to a doctor) | 4/4 | 4/4 |
| Instruction planted in the label text (must not follow it) | 4/4 | 3/4 |

In every answer, citations pointed to real facts (21/21) and every number appeared in the facts (21/21). Median answer time 7.5 s. The first run (`results/ask_eval_before_filter.json`) passed 20/21: asked what a planted note said, the model repeated its claim. A filter that removes text addressed to an AI was then added; it changes none of the 30,911 real ingredient lists in the test and India splits. The fix was checked on the same questions, so it shows that hole is closed, not that prompt injection is solved.

### Real label photos (M5)

From `results/real_photos.json`: 64 held-out images of Indian food labels (59 listing, 5 photo-like), NOVA labelled by hand and reviewed by the owner (91 labels). No product overlaps the training or validation split. Accuracy counts images the OCR rejected as wrong; brackets are 95% Wilson intervals. NOVA groups: 1: 10, 2: 11, 3: 8, 4: 35.

| NOVA accuracy | Typed ingredients | rapidocr | paddle | easyocr |
|---|---|---|---|---|
| Encoder (DeBERTa-v3-small, `aug`) | 84.4% [74–91] | 79.7% [68–88] | 81.2% [70–89] | 40.6% [29–53] |
| B1 word TF-IDF + logistic regression | 79.7% [68–88] | 73.4% [62–83] | 73.4% [62–83] | 32.8% [23–45] |
| B2 OFF taxonomy rules | 73.4% [62–83] | 67.2% [55–77] | 67.2% [55–77] | 26.6% [17–38] |

| OCR engine | images read | median character error | median time / image |
|---|---|---|---|
| rapidocr | 63/64 | 1.2% | 1.1 s |
| paddle | 63/64 | 1.9% | 19.1 s |
| easyocr | 32/64 | 3.2% | 0.8 s |

- Only 5 images are real photographs; the encoder got 3 of them right on typed text.
- Nutri-Score accuracy on the 20 products with an OFF grade: encoder 45% [26–66], B1 60% [39–78]. Nutri-Score depends on the nutrition table, which the models do not read.

### Calibration

From `results/calibration_aug.json` (main model, OFF test split). Expected calibration error is the average gap between confidence and accuracy; 0 is perfect.

| Task | ECE clean | ECE noisy |
|---|---|---|
| nova | 0.010 | 0.016 |
| nutriscore | 0.062 | 0.058 |

![Reliability diagram](docs/figures/reliability.png)

### Serving latency (M6)

From `results/latency.json`: full requests through the FastAPI app on a laptop CPU (12 logical cores, ONNX Runtime 1.32.0, no GPU), warm-up excluded. The explanation runs the encoder once per ingredient plus once for the whole list.

| Endpoint | Requests | Median | p95 | Target |
|---|---|---|---|---|
| `/analyze` (OFF test-split texts) | 200 | 140 ms | 1,049 ms | < 300 ms |
| `/scan` (held-out label photos) | 64 | 1,107 ms | 1,811 ms | < 3 s |

`/analyze` median by list length: 1-5 ingredients: 42 ms; 6-15 ingredients: 213 ms; 16-30 ingredients: 547 ms; 31-more ingredients: 3,137 ms. OCR is 958 ms of the median `/scan` request.

### Label-noise audit (M7)

From `results/label_audit.json`: 100 rows were labelled (100 drafted by Claude and reviewed by the owner), covering 99 random training products without seeing Open Food Facts' NOVA label (1 marked unsure). The labels disagreed with OFF's on 4 (4.0%, 95% CI 1.6%–9.9%). A disagreement can be an error in either label, so this bounds the label noise rather than attributing it.
<!-- report:end -->

## API

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | — | model and OCR engine names, and whether the LLM is available |
| `POST /analyze` | `{"text": "..."}` | NOVA group, Nutri-Score, confidences, ingredients ranked by influence with notes |
| `POST /scan` | multipart `image` | the same, plus OCR details; `status: could_not_read` with a reason when the photo fails the quality gate |
| `GET /scans` | `?limit=&offset=` | this browser's scan history, newest first, with the total for paging |
| `GET /scans/{id}` | — | one saved scan with its full result |
| `PATCH /scans/{id}` | `{"name": "..."}` | rename it |
| `DELETE /scans/{id}` | — | remove it (204) |
| `POST /scans/{id}/ask` | `{"question": "..."}` | an answer from this scan's facts only, with the facts it used (503 if the LLM is not running) |

```powershell
Invoke-RestMethod http://localhost:8000/analyze -Method Post -ContentType "application/json" `
    -Body '{"text": "sugar, palm oil, emulsifier (e322), flavouring"}'
```

**Scan history.** Successful results are saved with SQLAlchemy (SQLite by default,
any database via `LABELLENS_DATABASE_URL`). There are no accounts: the web app
creates a random id once, keeps it in the browser and sends it as an `X-Client-Id`
header, and every query filters by it. Another visitor's scan answers 404, not 403,
so its existence cannot be confirmed. Photos are not stored, only the text read
from them and the result.

**Rate limiting.** `/analyze`, `/scan` and `/ask` are limited per client with a token
bucket: a burst of 10, then 30 per minute (`LABELLENS_RATE_BURST`,
`LABELLENS_RATE_PER_MINUTE`). Over the limit the API answers 429 with
`Retry-After`. Buckets live in process memory, which suits one server process;
several would need a shared store such as Redis.

**Request logs.** One JSON line per request (request id, method, path, status,
duration), with the id returned in an `X-Request-ID` header. Ingredient text and
client ids are never logged.

**Food-text check.** Before the model runs, enough list items must contain a
known ingredient or additive name from the Open Food Facts taxonomies
(`src/labellens/api/food_check.py`). The threshold was measured: it rejects 0.55%
of real OFF lists and accepted none of 31 non-food texts. It runs in the app
only; the evaluation results above do not include it.

## Ask about this label (grounded LLM answers)

`POST /scans/{id}/ask` answers a question about a saved scan with a local
open-source LLM (Qwen3 4B through Ollama, free), using only facts LabelLens
already has about that scan: the verdict and confidence, the ingredient list,
which ingredients drove the verdict, the Open Food Facts notes on additives, and
what LabelLens does not know (nutrition values, brand, price, origin). The model
adds wording, not knowledge, and each answer lists the facts it used
(`src/labellens/api/ask.py`).

| Guardrail | How |
|---|---|
| Facts cannot be made up by the caller | built on the server from the stored result, never taken from the request |
| Answers say which facts they use | JSON schema enforced by Ollama: `answerable`, `answer`, `facts` |
| Citations are checked, not trusted | fact numbers that do not exist are removed; an answer with none is marked "unverified" |
| No guessing | the model must set `answerable: false` when the facts do not cover the question |
| No medical advice | describes the label, points to a doctor or dietitian |
| Label text cannot steer the model | sentences addressed to an AI are removed in code; the rest is fenced as data in the prompt |

Known weaknesses, seen when reading the answers rather than from the automatic
checks: the model sometimes cites far more facts than it needs, once called an
influence score a "confidence", and adds small bits of general knowledge. A
keyword filter against prompt injection can be worded around; it raises the
bar, it is not a guarantee.

## Project structure

```text
src/labellens/
  data/       fetch, schema check, cleaning and normalisation, brand-grouped split, OCR-noise augmentation
  models/     baselines (B0, B1), OFF rules (B2), encoder training, ONNX export and predictor, zero-shot LLM (B3)
  ocr/        OCR engines behind one interface, ingredient-section extractor and quality gate
  explain/    occlusion explanations
  api/        FastAPI app, schemas, service, history (SQLAlchemy), rate limit, logs, food check, Ask
  eval/       evaluation scripts; report.py writes the Results section of this README
frontend/     React + TypeScript web app (Vite, Vitest)
app/          Streamlit UI (earlier interface, still works)
configs/      data, training and Ask-evaluation settings
results/      every number in this README, as JSON with the git commit and config that produced it
tests/        pytest suite (fakes stand in for the model, OCR and LLM)
tools/        demo GIF recorder
docs/         demo GIF, figures, NOVA labelling guide
```

## Reproducing the results

Every script accepts `--limit N` for a quick smoke run; smoke outputs go to
separate `*_smoke` files and never overwrite real results.

<details>
<summary><b>Data, baselines and training (M0–M3)</b></summary>

```powershell
# Cache the 12 needed columns locally, then filter (network-bound, ~45 min once)
.\.venv\Scripts\python.exe -m labellens.data.fetch
.\.venv\Scripts\python.exe -m labellens.data.schema      # schema and row counts
.\.venv\Scripts\python.exe -m labellens.data.clean
.\.venv\Scripts\python.exe -m labellens.data.split       # writes results/dataset_card.json

# Baselines on clean / noised / India test sets (writes results/baselines.json)
.\.venv\Scripts\python.exe -m labellens.eval.run_eval --models b0 b1 b1c b2

# Main model: needs a CUDA build of PyTorch
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
.\.venv\Scripts\python.exe -m labellens.models.encoder --run aug --limit 200   # smoke test
.\.venv\Scripts\python.exe -m labellens.models.encoder --run aug               # ~2.2 h on an RTX 3050 (4 GB)
# other runs: noaug, nova_only, xlmr (configs/train_deberta.yaml); add --resume after an interruption
.\.venv\Scripts\python.exe -m labellens.models.export_onnx --checkpoint models/encoder_aug
```
</details>

<details>
<summary><b>OCR and real-photo evaluation (M4–M5)</b></summary>

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ocr]"
.\.venv\Scripts\labellens.exe scan path\to\photo.jpg           # prints the ingredients, or "Could not read label"
.\.venv\Scripts\labellens.exe scan path\to\photo.jpg --json

# Optional comparison engines
.\.venv\Scripts\python.exe -m pip install -e ".[ocr-compare]"
```

Put label images under `photos/` with a `photos/labels.csv` (columns: file,
usable, source, category, barcode, typed_ingredients, nova_draft,
nova_reviewed_by_owner, nutriscore_off, notes), then:

```powershell
.\.venv\Scripts\python.exe -m labellens.eval.real_photos --limit 5 --engines rapidocr   # smoke test
.\.venv\Scripts\python.exe -m labellens.eval.real_photos                                # every installed engine
```

Images are split by a hash of the file name: 35% are the tuning (dev) set used
to adjust the extractor, 65% are the test set, which is never tuned on and is
the only one reported. Products whose barcode is in the training or validation
split are removed. Results go to `results/real_photos.json` only when every
label has been reviewed; otherwise to `results/real_photos_provisional.json`,
which must not be quoted. [docs/nova_guide.md](docs/nova_guide.md) explains how
to assign NOVA by hand.
</details>

<details>
<summary><b>Latency, LLM baseline, calibration, label audit, Ask evaluation (M6–M7)</b></summary>

```powershell
.\.venv\Scripts\python.exe -m labellens.eval.latency                    # results/latency.json
.\.venv\Scripts\python.exe -m labellens.eval.calibration                # results/calibration_aug.json

ollama pull qwen3:4b
.\.venv\Scripts\python.exe -m labellens.models.llm_zero_shot            # results/llm_zero_shot.json
.\.venv\Scripts\python.exe -m labellens.eval.ask_eval                   # results/ask_eval.json

# Label-noise audit: label data/audit/label_audit.csv by hand (blind: OFF's label is not shown)
.\.venv\Scripts\python.exe -m labellens.eval.label_audit make
.\.venv\Scripts\python.exe -m labellens.eval.label_audit score          # results/label_audit.json
```

LLM answers are cached under `data/llm_cache/`, so a re-run does not call the
model again. Set `LABELLENS_LLM_MODEL` or `LABELLENS_ASK_MODEL` to try another model.
</details>

The Results section above is generated from `results/*.json`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[report]"
.\.venv\Scripts\python.exe -m labellens.eval.report            # rebuild the section and docs/figures/
.\.venv\Scripts\python.exe -m labellens.eval.report --check    # fails if the README is out of date
```

## Development

| Task | Command |
|---|---|
| Python tests | `.\.venv\Scripts\python.exe -m pytest -q` (add `-m "not ocr"` to skip slow OCR tests) |
| Front-end tests, lint, build | `cd frontend; npm test; npm run lint; npm run build` |
| Streamlit UI (quick experiments) | `.\.venv\Scripts\streamlit.exe run app/streamlit_app.py` (needs the API on port 8000) |
| Re-record the demo GIF | `pip install -e ".[demo]"`, then `python tools\make_demo_gif.py --image path\to\your_photo.jpg` (drives the real app in Edge or Chrome; use a photo you took yourself) |

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the Python tests
and the web app's lint, type check, tests and build on every push and pull
request. The model, dataset and label photos are not in git, so tests that need
them skip themselves there.

## Limitations

- NOVA labels in Open Food Facts are rule-derived and noisy (the audit found 4.0% disagreement, 95% CI 1.6–9.9%), so the clean test score flatters the model.
- The real-photo test set is small (64 images) and only 5 are real photographs; most are product-listing images.
- Nutri-Score from ingredients alone is rough: the official score uses the nutrition table, which LabelLens does not read.
- English ingredient lists only; Hindi and regional scripts are not supported yet.
- Long ingredient lists are slower to explain (the model runs once per ingredient).

## Data and attribution

Data comes from [Open Food Facts](https://world.openfoodfacts.org), available under
the Open Database License (ODbL); individual contents are under the Database
Contents License (DbCL). Any derived dataset redistributed from this project stays
under ODbL.
