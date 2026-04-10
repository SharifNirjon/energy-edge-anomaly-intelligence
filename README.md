# Energy Edge Anomaly Intelligence

End-to-end industrial time-series anomaly detection with edge-ready inference, production API serving, and operator-facing explanations.

This repository showcases a complete applied ML workflow for predictive maintenance:
- Time-series feature ingestion and preprocessing
- Autoencoder-based anomaly scoring
- ONNX Runtime inference for low-latency deployment
- FastAPI endpoints for real-time and batch operations
- Rule-based explanation layer for actionable diagnostics

## Project Highlights

- Real-time anomaly detection from vibration-derived features
- Quantized/ONNX model support for edge environments
- Sensor-specific prediction history and monitoring stats
- Dockerized service with health checks
- Repeatable API smoke tests and CI pipeline

## Architecture

```text
Sensor Features -> Preprocess/Scale -> ONNX Autoencoder -> Reconstruction Error
																													-> Thresholding -> Severity
																													-> Explanation Layer
																													-> FastAPI Response
```

## Tech Stack

- Python
- NumPy, scikit-learn
- ONNX, ONNX Runtime
- FastAPI, Uvicorn, Pydantic
- Docker, Docker Compose
- GitHub Actions

## Repository Layout

```text
your-project/
	src/
		api.py                    # FastAPI application and endpoints
		edge_inference.py         # Model loading, preprocessing, inference
		llm_explainer.py          # Explanation generation layer
		anomaly_detector.py       # Additional anomaly logic
	models/
		autoencoder.onnx
		autoencoder_quantized.onnx
		autoencoder.pt
	data/cwru/
		*.mat, scaler.pkl, threshold/features arrays
	test_api.py                 # End-to-end API smoke tests
	Dockerfile
	docker-compose.yml
	requirements.txt
	.github/workflows/api-smoke-tests.yml
```

## API Endpoints

- `GET /health` : service/model readiness
- `POST /predict` : single sample prediction
- `POST /predict_batch` : batch prediction
- `GET /sensor/{sensor_id}/history` : sensor error history
- `GET /stats` : aggregate runtime metrics
- `GET /docs` : Swagger UI

## Quick Start (Local)

From repository root:

```powershell
cd "your-project"
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
..\.venv\Scripts\python.exe -m uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

Verify health:

```powershell
Invoke-WebRequest -UseBasicParsing http://localhost:8000/health | Select-Object -ExpandProperty Content
```

Open docs:

- http://localhost:8000/docs

## Run with Docker

Build and run directly:

```powershell
docker build -t energy-edge-anomaly-intelligence -f "your-project/Dockerfile" "your-project"
docker run --rm -p 8000:8000 energy-edge-anomaly-intelligence
```

Or use compose:

```powershell
docker compose -f "your-project/docker-compose.yml" up -d --build
```

## Smoke Tests

Run verbose tests:

```powershell
cd "your-project"
..\.venv\Scripts\python.exe -u test_api.py --base-url http://localhost:8000
```

Run summary-only:

```powershell
..\.venv\Scripts\python.exe -u test_api.py --base-url http://localhost:8000 --quiet
```

## Example Request

```json
{
	"rms": 1.2,
	"peak": 2.1,
	"p2p": 3.8,
	"mean": 0.05,
	"std": 0.3,
	"sensor_id": "bearing_01",
	"timestamp": "2026-04-11T00:00:00+00:00"
}
```

## Example Response (Truncated)

```json
{
	"is_anomaly": true,
	"reconstruction_error": 52.2793,
	"error_ratio": 34.5914,
	"severity": "CRITICAL",
	"explanation": "An anomaly is detected with critical severity...",
	"sensor_id": "bearing_01"
}
```

## CI

Automated smoke testing is configured in:

- `.github/workflows/api-smoke-tests.yml`

The workflow:
- installs runtime dependencies,
- starts the API server,
- waits for `/health`,
- runs API smoke tests.

## Known Limitations

- Current prediction history is in-memory (non-persistent).
- Explainer is rule-based by default (designed to be replaceable with external LLM providers).
- No authentication/rate-limiting layer yet on API endpoints.

## Roadmap

- Persistent storage for sensor history and events
- Model registry and automated retraining hooks
- Drift detection and alert thresholds by asset class
- Optional LLM provider integration for richer maintenance narratives

