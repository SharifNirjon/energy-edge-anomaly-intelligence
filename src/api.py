"""
FastAPI endpoint for bearing anomaly detection
Production-ready REST API
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import numpy as np
import time
import json
from datetime import datetime
import logging

# Import our modules
from edge_inference import EdgeInference
from llm_explainer import AnomalyExplainer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Bearing Anomaly Detection API",
    description="Real-time bearing health monitoring with LLM explanations",
    version="1.0.0"
)

# Add CORS middleware (allow all origins for now)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
inference_engine = None
llm_explainer = None
prediction_history = {}


# ============ Data Models ============

class BearingFeatures(BaseModel):
    """Input: Raw bearing vibration features"""
    rms: float = Field(..., description="RMS vibration")
    peak: float = Field(..., description="Peak acceleration")
    p2p: float = Field(..., description="Peak-to-peak")
    mean: float = Field(..., description="Mean value")
    std: float = Field(..., description="Standard deviation")
    sensor_id: Optional[str] = Field(None, description="Sensor identifier")
    timestamp: Optional[str] = Field(None, description="ISO 8601 timestamp")


class PredictionResult(BaseModel):
    """Output: Anomaly detection result"""
    is_anomaly: bool
    reconstruction_error: float
    error_ratio: float
    severity: str
    explanation: str
    timestamp: str
    inference_time_ms: float
    sensor_id: Optional[str]


class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""
    features_list: List[BearingFeatures]


class BatchPredictionResult(BaseModel):
    """Batch prediction result"""
    n_samples: int
    n_anomalies: int
    timestamp: str
    results: List[PredictionResult]


class HealthCheckResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    llm_provider: str
    inference_engine: str
    timestamp: str


# ============ Initialization ============

def initialize_models():
    """Initialize inference engine and LLM on startup"""
    global inference_engine, llm_explainer
    
    logger.info("Initializing models...")
    
    try:
        # Initialize inference engine
        inference_engine = EdgeInference(
            model_path="models/autoencoder_quantized.onnx",
            use_quantized=True
        )
        logger.info("✓ Inference engine loaded")
    except Exception as e:
        logger.error(f"Failed to load inference engine: {e}")
        raise
    
    try:
        # Initialize LLM explainer (fallback to rule-based)
        llm_explainer = AnomalyExplainer(provider="rule_based")
        logger.info("✓ LLM explainer initialized")
    except Exception as e:
        logger.warning(f"Failed to initialize LLM: {e}. Using rule-based.")
        llm_explainer = AnomalyExplainer(provider="rule_based")


# ============ API Endpoints ============

@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    initialize_models()


@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """
    Health check endpoint
    
    Returns: Health status and loaded models info
    """
    return HealthCheckResponse(
        status="healthy" if inference_engine and llm_explainer else "degraded",
        model_loaded=inference_engine is not None,
        llm_provider=llm_explainer.provider if llm_explainer else "none",
        inference_engine="ONNX Runtime",
        timestamp=datetime.utcnow().isoformat()
    )


@app.post("/predict", response_model=PredictionResult)
async def predict(features: BearingFeatures):
    """
    Single bearing prediction endpoint
    
    Args:
        features: BearingFeatures object with vibration metrics
    
    Returns:
        PredictionResult with anomaly detection and explanation
    """
    
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Prepare input
        feature_array = np.array([
            features.rms,
            features.peak,
            features.p2p,
            features.mean,
            features.std
        ], dtype=np.float32)
        
        # Preprocess
        preprocessed = inference_engine.preprocess(feature_array)
        
        # Inference
        inference_result = inference_engine.infer(preprocessed)
        
        # Get explanation from LLM
        explanation_result = llm_explainer.explain_anomaly(
            reconstruction_error=inference_result["reconstruction_error"],
            features={
                "rms": features.rms,
                "peak": features.peak,
                "p2p": features.p2p,
                "mean": features.mean,
                "std": features.std
            },
            threshold=inference_result["threshold"],
            history=prediction_history.get(features.sensor_id, [])[-10:] if features.sensor_id else None
        )
        
        # Update history
        if features.sensor_id:
            if features.sensor_id not in prediction_history:
                prediction_history[features.sensor_id] = []
            prediction_history[features.sensor_id].append(
                inference_result["reconstruction_error"]
            )
            # Keep only last 100
            if len(prediction_history[features.sensor_id]) > 100:
                prediction_history[features.sensor_id].pop(0)
        
        # Prepare response
        result = PredictionResult(
            is_anomaly=inference_result["is_anomaly"],
            reconstruction_error=inference_result["reconstruction_error"],
            error_ratio=inference_result["reconstruction_error"] / inference_result["threshold"],
            severity=explanation_result["severity"],
            explanation=explanation_result["explanation"],
            timestamp=features.timestamp or datetime.utcnow().isoformat(),
            inference_time_ms=inference_result["inference_time_ms"],
            sensor_id=features.sensor_id
        )
        
        logger.info(f"Prediction: {result.sensor_id} - Anomaly: {result.is_anomaly}")
        
        return result
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_batch", response_model=BatchPredictionResult)
async def predict_batch(request: BatchPredictionRequest):
    """
    Batch prediction endpoint
    
    Args:
        request: List of BearingFeatures
    
    Returns:
        BatchPredictionResult with all predictions
    """
    
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = []
        n_anomalies = 0
        
        for features in request.features_list:
            # Call single predict endpoint
            result = await predict(features)
            results.append(result)
            
            if result.is_anomaly:
                n_anomalies += 1
        
        return BatchPredictionResult(
            n_samples=len(request.features_list),
            n_anomalies=n_anomalies,
            timestamp=datetime.utcnow().isoformat(),
            results=results
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sensor/{sensor_id}/history")
async def get_sensor_history(sensor_id: str, limit: int = 50):
    """
    Get prediction history for a sensor
    
    Args:
        sensor_id: Sensor identifier
        limit: Max number of recent predictions
    
    Returns:
        List of recent reconstruction errors
    """
    
    history = prediction_history.get(sensor_id, [])
    return {
        "sensor_id": sensor_id,
        "history": history[-limit:],
        "count": len(history),
        "latest": history[-1] if history else None
    }


@app.get("/stats")
async def get_stats():
    """Get system statistics"""
    
    total_predictions = sum(len(h) for h in prediction_history.values())
    n_sensors = len(prediction_history)
    
    return {
        "total_predictions": total_predictions,
        "n_sensors_monitored": n_sensors,
        "sensors": list(prediction_history.keys()),
        "timestamp": datetime.utcnow().isoformat()
    }


# ============ Root Endpoint ============

@app.get("/")
async def root():
    """API documentation"""
    return {
        "name": "Bearing Anomaly Detection API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "GET - Health check",
            "/predict": "POST - Single prediction",
            "/predict_batch": "POST - Batch predictions",
            "/sensor/{sensor_id}/history": "GET - Sensor history",
            "/stats": "GET - System statistics",
            "/docs": "GET - Interactive API docs (Swagger)"
        },
        "example": {
            "POST /predict": {
                "rms": 2.5,
                "peak": 4.2,
                "p2p": 6.1,
                "mean": 0.1,
                "std": 0.5,
                "sensor_id": "bearing_01",
                "timestamp": "2024-04-09T10:30:00Z"
            }
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )