FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HOME=/opt/hf

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Documents and ingest code change rarely, so the slow index build is cached in its own layer.
COPY documents documents
COPY data/supersession.yaml data/supersession.yaml
COPY config/pipeline.yaml config/pipeline.yaml
COPY ingest ingest
RUN python -m ingest.build_index

COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
