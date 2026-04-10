"""
Test the API locally.
Run after starting the API server.
"""

import json
import time
import argparse
from datetime import datetime, timezone

import requests

BASE_URL = "http://localhost:8000"
VERBOSE = True


def _log(message):
    if VERBOSE:
        print(message)


def test_health():
    """Test health endpoint."""
    _log("\n" + "=" * 70)
    _log("TEST 1: Health Check")
    _log("=" * 70)

    response = requests.get(f"{BASE_URL}/health")
    _log(response.json())
    assert response.status_code == 200


def test_single_prediction():
    """Test single prediction."""
    _log("\n" + "=" * 70)
    _log("TEST 2: Single Prediction")
    _log("=" * 70)

    normal_data = {
        "rms": 1.2,
        "peak": 2.1,
        "p2p": 3.8,
        "mean": 0.05,
        "std": 0.3,
        "sensor_id": "bearing_01",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    response = requests.post(f"{BASE_URL}/predict", json=normal_data)
    result = response.json()
    _log(json.dumps(result, indent=2))
    assert response.status_code == 200
    assert "is_anomaly" in result
    assert "explanation" in result


def test_anomaly_prediction():
    """Test anomaly prediction."""
    _log("\n" + "=" * 70)
    _log("TEST 3: Anomaly Prediction")
    _log("=" * 70)

    anomaly_data = {
        "rms": 5.2,
        "peak": 8.1,
        "p2p": 12.3,
        "mean": 0.1,
        "std": 0.8,
        "sensor_id": "bearing_01",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    response = requests.post(f"{BASE_URL}/predict", json=anomaly_data)
    result = response.json()
    _log(json.dumps(result, indent=2))
    assert response.status_code == 200
    assert result["severity"] in ["CRITICAL", "HIGH", "MEDIUM"]


def test_batch_prediction():
    """Test batch prediction."""
    _log("\n" + "=" * 70)
    _log("TEST 4: Batch Prediction")
    _log("=" * 70)

    batch_data = {
        "features_list": [
            {
                "rms": 1.2,
                "peak": 2.1,
                "p2p": 3.8,
                "mean": 0.05,
                "std": 0.3,
                "sensor_id": "bearing_01",
            },
            {
                "rms": 5.2,
                "peak": 8.1,
                "p2p": 12.3,
                "mean": 0.1,
                "std": 0.8,
                "sensor_id": "bearing_02",
            },
            {
                "rms": 2.0,
                "peak": 3.5,
                "p2p": 5.2,
                "mean": 0.08,
                "std": 0.4,
                "sensor_id": "bearing_03",
            },
        ]
    }

    response = requests.post(f"{BASE_URL}/predict_batch", json=batch_data)
    result = response.json()
    _log(f"Processed {result['n_samples']} samples")
    _log(f"Anomalies detected: {result['n_anomalies']}")
    assert response.status_code == 200
    assert result["n_samples"] == 3


def test_sensor_history():
    """Test sensor history endpoint."""
    _log("\n" + "=" * 70)
    _log("TEST 5: Sensor History")
    _log("=" * 70)

    sensor_id = f"bearing_test_{int(time.time() * 1000)}"

    for i in range(5):
        data = {
            "rms": 1.2 + i * 0.5,
            "peak": 2.1 + i * 0.3,
            "p2p": 3.8 + i * 0.4,
            "mean": 0.05,
            "std": 0.3 + i * 0.1,
            "sensor_id": sensor_id,
        }
        requests.post(f"{BASE_URL}/predict", json=data)
        time.sleep(0.1)

    response = requests.get(f"{BASE_URL}/sensor/{sensor_id}/history")
    result = response.json()
    _log(json.dumps(result, indent=2))
    assert response.status_code == 200
    assert len(result["history"]) == 5


def test_stats():
    """Test stats endpoint."""
    _log("\n" + "=" * 70)
    _log("TEST 6: System Statistics")
    _log("=" * 70)

    response = requests.get(f"{BASE_URL}/stats")
    result = response.json()
    _log(json.dumps(result, indent=2))
    assert response.status_code == 200


def run_all_tests():
    """Run all tests."""
    _log("\n" + "#" * 70)
    _log("# BEARING ANOMALY DETECTION API - TEST SUITE")
    _log("#" * 70)

    try:
        requests.get(f"{BASE_URL}/health", timeout=2)
        _log(f"\nAPI is running at {BASE_URL}")
    except requests.exceptions.RequestException:
        print("API is not running.")
        print("Start it with: python -m uvicorn src.api:app --reload")
        return

    try:
        test_health()
        test_single_prediction()
        test_anomaly_prediction()
        test_batch_prediction()
        test_sensor_history()
        test_stats()

        print("ALL TESTS PASSED")
        _log("\n" + "#" * 70)
        _log("ALL TESTS PASSED")
        _log("#" * 70 + "\n")
    except AssertionError as exc:
        print(f"\nTest failed: {exc}")
    except Exception as exc:
        print(f"\nError: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run API smoke tests.")
    parser.add_argument(
        "--base-url",
        default=BASE_URL,
        help="API base URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print pass/fail summary.",
    )
    args = parser.parse_args()

    BASE_URL = args.base_url.rstrip("/")
    VERBOSE = not args.quiet

    run_all_tests()
