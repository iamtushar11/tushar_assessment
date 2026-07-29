FROM python:3.11-slim

# System deps kept minimal; pypdf + chromadb are pure-python wheels.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# Install Python deps first for better layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Pre-download the embedding model into the image so first run is offline-capable.
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# App code. The data/ folder lives one level up in the repo; mount or copy it in.
COPY . /app/q1
WORKDIR /app/q1

# Data is expected at /app/data (mount the repo's data dir there), or override
# DATA_DIR via the env file.
ENV DATA_DIR=/app/data \
    CHROMA_DIR=/app/q1/chroma_db

# Default: ingest (if needed) and answer the demo question. Override the command
# to pass --ask "...". Provide config via --env-file.
ENTRYPOINT ["python", "main.py"]
