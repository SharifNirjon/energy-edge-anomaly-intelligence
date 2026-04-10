FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir fastapi uvicorn numpy onnxruntime scikit-learn

COPY src/ ./src/
COPY models/ ./models/
RUN mkdir -p /app/data/cwru
COPY data/cwru/scaler.pkl /app/data/cwru/scaler.pkl
COPY data/cwru/anomaly_threshold.npy /app/data/cwru/anomaly_threshold.npy

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "/app/src"]