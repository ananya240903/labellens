# LabelLens

Photograph the back of a food packet and get an estimate of how processed it is
(NOVA group 1–4) and how nutritious it is (Nutri-Score A–E), with the ingredients
that drove the verdict.

> **Informational only.** LabelLens is a student project. It is not dietary or
> medical advice.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design and [HANDOFF.md](HANDOFF.md)
for the build plan.

## Status

| Milestone | State |
|---|---|
| M0 Schema check and skeleton | done — see `results/schema.json` |
| M1 Dataset | done — see `results/dataset_card.json` |
| M2 Baselines | done — see `results/baselines.json` |
| M3 Main model | done — see `results/encoder_aug.json` (ablations: `encoder_noaug.json`, `encoder_nova_only.json`; `xlmr` not yet run) |
| M4 OCR and extraction | done — `labellens scan photo.jpg` |
| M5 Real-photo evaluation | done — see `results/real_photos.json` |
| M6 Explanation, API, UI, Docker | done — `docker run` serves the app; see `results/latency.json` |
| M7 Zero-shot LLM baseline and report | not yet run |

## Results

Every number in this section comes from `results/*.json`.

### Real label photos (M5)

From `results/real_photos.json`: 64 held-out test images of Indian food labels
(59 from product listings, 5 photographs), NOVA hand-labelled and reviewed by the
owner. No product overlaps the training or validation split. Accuracy counts
images the OCR rejected as wrong; brackets are 95% Wilson intervals.

| NOVA accuracy | Typed ingredients | RapidOCR (default) | PaddleOCR | EasyOCR |
|---|---|---|---|---|
| Encoder (DeBERTa-v3-small, `aug`) | **84.4%** [74–91] | **79.7%** [68–88] | **81.2%** [70–89] | 40.6% [29–53] |
| B1 word TF-IDF + logistic regression | 79.7% [68–88] | 73.4% [62–83] | 73.4% [62–83] | 32.8% [23–45] |
| B2 OFF taxonomy rules | 73.4% [62–83] | 67.2% [55–77] | 67.2% [55–77] | 26.6% [17–38] |

- RapidOCR and PaddleOCR each read 63 of 64 images; RapidOCR takes about 1.1 s
  per image on CPU against 19 s. EasyOCR's confidence gate rejected half the images.
- With 64 images the encoder is clearly ahead of B2 but its interval overlaps B1's.
- The set leans towards group 4 (35 of 64; groups 1–3 have 8–11 each), and only
  5 images are real photographs (encoder 3 of 5 correct on typed text).
- Nutri-Score from ingredients alone is weak on the 20 products with a label:
  encoder 45% [26–66], B1 60% [39–78]. Nutri-Score depends on the nutrition table,
  which the models do not read.

### Serving latency (M6)

From `results/latency.json`: full requests through the FastAPI app on a laptop
CPU (AMD, 12 logical cores, ONNX Runtime, no GPU), warm-up excluded. The model
and explanation run together: occlusion runs the encoder once per ingredient
plus once for the whole list.

| Endpoint | Requests | Median | p95 | Target |
|---|---|---|---|---|
| `/analyze` (OFF test-split texts) | 200 | 140 ms | 1,049 ms | < 300 ms |
| `/scan` (held-out label photos) | 64 | 1,107 ms | 1,811 ms | < 3 s |

`/analyze` meets its target at the median but not at p95, and the time grows
with list length: median 43 ms for 1–5 ingredients, 213 ms for 6–15, 547 ms for
16–30. OCR is 958 ms of the median `/scan` request.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

## Reproducing

```powershell
# M1 step 1: cache the 12 needed columns locally, then filter.
# Network-bound: about 45 minutes on a 25 Mbit/s connection. Runs once.
.\.venv\Scripts\python.exe -m labellens.data.fetch

# M0: schema and row counts (reads the local cache from the step above)
.\.venv\Scripts\python.exe -m labellens.data.schema

# M1 steps 2-3: clean, then split (writes results/dataset_card.json)
.\.venv\Scripts\python.exe -m labellens.data.clean
.\.venv\Scripts\python.exe -m labellens.data.split

# M2: baselines on clean / noised / India test sets (writes results/baselines.json)
# b0 majority, b1 word TF-IDF, b1c character TF-IDF, b2 OFF rules on raw text
.\.venv\Scripts\python.exe -m labellens.eval.run_eval --models b0 b1 b1c b2

# M3: main model. Needs a CUDA build of PyTorch first:
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -e ".[train]"
.\.venv\Scripts\python.exe -m labellens.models.encoder --run aug --limit 200   # smoke test
.\.venv\Scripts\python.exe -m labellens.models.encoder --run aug               # ~2.2 h on an RTX 3050 (4 GB)
# other runs: noaug, nova_only, xlmr (see configs/train_deberta.yaml)
.\.venv\Scripts\python.exe -m labellens.models.export_onnx --checkpoint models/encoder_aug

# M4: OCR. Default engine: RapidOCR (PaddleOCR models on ONNX Runtime, CPU).
.\.venv\Scripts\python.exe -m pip install -e ".[ocr]"
.\.venv\Scripts\labellens.exe scan path\to\photo.jpg                  # prints ingredients, or "Could not read label"
.\.venv\Scripts\labellens.exe scan path\to\photo.jpg --json

# Optional comparison engines (PaddleOCR runtime, EasyOCR) for the M5 evaluation:
.\.venv\Scripts\python.exe -m pip install -e ".[ocr-compare]"
.\.venv\Scripts\python.exe -m pip install torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install scikit-image ninja
.\.venv\Scripts\python.exe -m pip install --no-deps easyocr
.\.venv\Scripts\labellens.exe scan path\to\photo.jpg --engine easyocr
```

To evaluate on your own label images (M5), put them under `photos/` with a
`photos/labels.csv` (columns: file, usable, source, category, barcode,
typed_ingredients, nova_draft, nova_reviewed_by_owner, nutriscore_off, notes) and run:

```powershell
.\.venv\Scripts\python.exe -m labellens.eval.real_photos --limit 5 --engines rapidocr   # smoke test
.\.venv\Scripts\python.exe -m labellens.eval.real_photos                                # every installed engine
```

The images are split by a hash of the file name: 35% are the tuning (dev) set
used to adjust the ingredient-section extractor, 65% are the test set, which is
never tuned on and is the only one reported. `--subset dev` scores the tuning set.

It removes products whose barcode is in the training or validation split, scans
each image with each OCR engine, and scores the encoder, B1 and B2 on typed text
and on OCR text. The output is `results/real_photos.json` only when every label
has been reviewed (`nova_reviewed_by_owner = yes`); otherwise it is written to
`results/real_photos_provisional.json`, which must not be quoted.
[docs/nova_guide.md](docs/nova_guide.md) explains how to assign NOVA by hand.

Tests that load a real OCR engine are slow; skip them with `pytest -m "not ocr"`.

### Running the app (M6)

The API serves the exported ONNX model (no PyTorch needed) and explains each
verdict by occlusion: every ingredient is removed in turn and the drop in the
verdict's log-odds is its influence.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ocr,serve]"
.\.venv\Scripts\uvicorn.exe labellens.api.main:app --port 8000     # API; docs at http://localhost:8000/docs
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py             # UI at http://localhost:8501 (second terminal)
.\.venv\Scripts\python.exe -m labellens.eval.latency                # writes results/latency.json
```

Or with Docker (CPU only; needs `models/encoder_aug/model.onnx` from M3):

```powershell
docker build -t labellens .
docker run --rm -p 8501:8501 -p 8000:8000 labellens
```

From a phone on the same Wi-Fi, open `http://<laptop-ip>:8501` and use **Upload
photo**, which offers the phone camera. The **Take photo** tab needs `https://`
(browsers only allow live camera access on secure pages or localhost).

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | — | model and OCR engine names |
| `POST /analyze` | `{"text": "..."}` | NOVA group, Nutri-Score grade, confidences, ingredients ranked by influence with notes |
| `POST /scan` | multipart `image` | the same, plus OCR info; `status: could_not_read` and a reason when the photo fails the quality gate |

Every script accepts `--limit N` for a quick smoke run; smoke outputs go to
separate `*_smoke` files and never overwrite real results.

## Data and attribution

Data comes from [Open Food Facts](https://world.openfoodfacts.org), available under
the Open Database License (ODbL); individual contents are under the Database
Contents License (DbCL). Any derived dataset redistributed from this project stays
under ODbL.
