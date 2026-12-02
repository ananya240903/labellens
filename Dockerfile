# LabelLens serving image: CPU only, ONNX Runtime, no PyTorch.
#
#   docker build -t labellens .
#   docker run --rm -p 8501:8501 -p 8000:8000 labellens
#
# Web app (React): http://localhost:8000     API docs: http://localhost:8000/docs
# Streamlit UI:    http://localhost:8501
#
# Needs the exported model in models/encoder_aug/ (model.onnx, tokenizer.json,
# train_config.json): see README, M3.

# --- stage 1: build the React web app. Only its output (static files) goes
# into the final image; Node.js and node_modules stay behind in this stage.
FROM node:24-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# --- stage 2: the Python service
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# OpenCV (used by RapidOCR) needs these system libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Dependencies first, with an empty package, so this slow layer is cached
#    and only re-runs when pyproject.toml changes. Editable install: the code
#    then finds configs/ and models/ relative to /app, as in the repo.
COPY pyproject.toml ./
RUN mkdir -p src/labellens && touch src/labellens/__init__.py \
    && pip install -e ".[ocr,serve]"

# 2. The model (~570 MB), before the code: Docker rebuilds every layer after
#    the first one that changed, so code edits then do not re-copy the model.
COPY models/encoder_aug/model.onnx models/encoder_aug/tokenizer.json \
     models/encoder_aug/tokenizer_config.json models/encoder_aug/train_config.json \
     ./models/encoder_aug/

# 3. Code and configs.
COPY configs ./configs
COPY src ./src
COPY app ./app
COPY .streamlit ./.streamlit
COPY --from=web /web/dist ./frontend/dist

# 4. Fetch the pinned OFF taxonomies (explanation notes) and the RapidOCR
#    models at build time, so the container starts without network access.
RUN python -c "from labellens.models.taxonomy import download; download()" \
    && python -c "from labellens.ocr.engines import get_engine; get_engine('rapidocr')"

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Two processes: the API (loads the model once) and the Streamlit UI that calls
# it. `wait -n` exits as soon as either one stops, so Docker sees the failure.
CMD ["bash", "-c", "uvicorn labellens.api.main:app --host 0.0.0.0 --port 8000 & streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --browser.gatherUsageStats false & wait -n"]
