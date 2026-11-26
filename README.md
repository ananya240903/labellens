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
| M3 Main model | not yet run |
| M4 OCR and extraction | done — `labellens scan photo.jpg` |
| M5 Real-photo evaluation | not yet run |
| M6 Explanation, API, UI, Docker | not yet run |
| M7 Zero-shot LLM baseline and report | not yet run |

## Results

Not yet run. Every number in this section will be generated from `results/*.json`.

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

Tests that load a real OCR engine are slow; skip them with `pytest -m "not ocr"`.

Every script accepts `--limit N` for a quick smoke run; smoke outputs go to
separate `*_smoke` files and never overwrite real results.

## Data and attribution

Data comes from [Open Food Facts](https://world.openfoodfacts.org), available under
the Open Database License (ODbL); individual contents are under the Database
Contents License (DbCL). Any derived dataset redistributed from this project stays
under ODbL.
