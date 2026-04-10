"""
Lightweight inference wrapper for edge deployment
Works with both ONNX and quantized models
"""

import numpy as np
import os
import time


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
DATA_DIR = os.path.join(PROJECT_DIR, "data", "cwru")
THRESHOLD_PATH = os.path.join(DATA_DIR, "anomaly_threshold.npy")


class EdgeInference:
    """
    Inference engine for edge deployment
    Supports ONNX Runtime for optimal performance
    """
    
    def __init__(self, model_path=os.path.join(MODELS_DIR, "autoencoder_quantized.onnx"), 
                 use_quantized=True):
        """
        Initialize inference engine
        
        Args:
            model_path: path to ONNX model
            use_quantized: use quantized model if available
        """
        
        self.model_path = model_path
        self.use_quantized = use_quantized
        self.scaler = None
        self.session = None
        self.threshold = None
        
        # Load ONNX Runtime
        try:
            import onnxruntime as ort
            print(f"✓ ONNX Runtime loaded")
            print(f"  Version: {ort.__version__}")
        except ImportError:
            print("❌ onnxruntime not installed. Installing...")
            os.system("pip install onnxruntime")
            import onnxruntime as ort
        
        # Load model
        self._load_model()
        
        # Load scaler
        self._load_scaler()

        # Load or calibrate anomaly threshold
        self._load_threshold()
    
    def _load_model(self):
        """Load ONNX model with ONNX Runtime"""
        
        import onnxruntime as ort

        standard_path = os.path.join(MODELS_DIR, "autoencoder.onnx")
        
        # Try quantized first
        if self.use_quantized:
            quantized_path = self.model_path.replace(".onnx", "_quantized.onnx")
            if os.path.exists(quantized_path):
                self.model_path = quantized_path
                print(f"✓ Loaded quantized model: {quantized_path}")
            elif os.path.exists(standard_path):
                self.model_path = standard_path
                print(f"⚠️ Quantized model not found. Using standard model: {standard_path}")
            else:
                print(f"⚠️ Quantized model not found. Looking for standard model: {standard_path}")
                self.model_path = standard_path
        
        try:
            self.session = ort.InferenceSession(
                self.model_path,
                providers=['CPUExecutionProvider']
            )
            print(f"✓ Model loaded: {os.path.basename(self.model_path)}")
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            raise
    
    def _load_scaler(self):
        """Load normalization scaler"""
        
        import pickle
        
        scaler_path = os.path.join(DATA_DIR, "scaler.pkl")
        if os.path.exists(scaler_path):
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)
            print(f"✓ Scaler loaded: {scaler_path}")
        else:
            print("⚠️ Scaler not found. Normalization will not be applied.")

    def _compute_reconstruction_errors(self, feature_batch):
        """Compute reconstruction errors for a batch of features."""

        input_name = self.session.get_inputs()[0].name
        errors = []

        for sample in feature_batch:
            model_input = sample.reshape(1, 1, -1).astype(np.float32)
            outputs = self.session.run(None, {input_name: model_input})
            reconstruction = outputs[0].squeeze()
            errors.append(float(np.mean((sample - reconstruction) ** 2)))

        return np.array(errors, dtype=np.float32)

    def _load_threshold(self):
        """Load a saved anomaly threshold or calibrate one from training data."""

        if os.path.exists(THRESHOLD_PATH):
            self.threshold = float(np.load(THRESHOLD_PATH))
            print(f"✓ Threshold loaded: {THRESHOLD_PATH} -> {self.threshold:.6f}")
            return

        train_path = os.path.join(DATA_DIR, "train_features.npy")
        if not os.path.exists(train_path):
            self.threshold = 0.05
            print("⚠️ Train features not found. Using default threshold: 0.05")
            return

        print(f"✓ Calibrating threshold from {train_path}")
        train_features = np.load(train_path).astype(np.float32)
        if train_features.ndim != 2 or train_features.shape[1] != 5:
            self.threshold = 0.05
            print("⚠️ Unexpected train feature shape. Using default threshold: 0.05")
            return

        errors = self._compute_reconstruction_errors(train_features)
        self.threshold = float(np.percentile(errors, 95))
        np.save(THRESHOLD_PATH, np.array(self.threshold, dtype=np.float32))
        print(f"✓ Calibrated threshold: {self.threshold:.6f}")
        print(f"✓ Threshold saved: {THRESHOLD_PATH}")
    
    def preprocess(self, raw_features):
        """
        Preprocess features for inference
        
        Args:
            raw_features: numpy array (shape: n_features,) or (1, n_features)
        
        Returns:
            preprocessed: normalized features ready for model
        """
        
        # Ensure 2D
        if raw_features.ndim == 1:
            raw_features = raw_features.reshape(1, -1)
        
        # Normalize
        if self.scaler is not None:
            normalized = self.scaler.transform(raw_features)
        else:
            normalized = raw_features
        
        return normalized.astype(np.float32)
    
    def infer(self, features):
        """
        Run inference on edge device
        
        Args:
            features: normalized features (shape: 1, 5)
        
        Returns:
            reconstruction: reconstructed features
            latent: latent representation
            reconstruction_error: MSE error
            is_anomaly: boolean (True if anomaly)
            timestamp: inference time in ms
        """
        
        start_time = time.time()
        
        # Reshape for model input (1, 1, 5)
        model_input = features.reshape(1, 1, 5).astype(np.float32)
        
        # Run inference
        input_name = self.session.get_inputs()[0].name
        output_names = [o.name for o in self.session.get_outputs()]
        
        outputs = self.session.run(output_names, {input_name: model_input})
        reconstruction = outputs[0]
        latent = outputs[1]
        
        # Calculate reconstruction error
        reconstruction_error = float(np.mean((features - reconstruction.squeeze())**2))
        
        # Determine if anomaly using calibrated threshold
        threshold = self.threshold if self.threshold is not None else 0.05
        is_anomaly = reconstruction_error > threshold
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        return {
            "reconstruction": reconstruction,
            "latent": latent,
            "reconstruction_error": reconstruction_error,
            "is_anomaly": bool(is_anomaly),
            "inference_time_ms": inference_time_ms,
            "threshold": threshold
        }
    
    def batch_infer(self, features_batch, return_timing=False):
        """
        Run inference on batch of features
        
        Args:
            features_batch: numpy array (shape: n_samples, n_features)
            return_timing: return per-sample timing
        
        Returns:
            results: dict with batch results
        """
        
        results = []
        
        for features in features_batch:
            result = self.infer(features)
            results.append(result)
        
        # Aggregate results
        reconstruction_errors = np.array([r["reconstruction_error"] for r in results])
        is_anomalies = np.array([r["is_anomaly"] for r in results])
        inference_times = np.array([r["inference_time_ms"] for r in results])
        
        return {
            "n_samples": len(features_batch),
            "reconstruction_errors": reconstruction_errors,
            "anomalies": is_anomalies,
            "n_anomalies": np.sum(is_anomalies),
            "avg_inference_time_ms": np.mean(inference_times),
            "total_inference_time_ms": np.sum(inference_times),
            "individual_results": results
        }


def benchmark_inference():
    """Benchmark inference speed on edge"""
    
    print("\n" + "="*70)
    print("EDGE INFERENCE BENCHMARKING")
    print("="*70)
    
    # Initialize inference engine
    print("\nInitializing inference engine...")
    engine = EdgeInference(use_quantized=True)
    
    # Load saved test data when available so results reflect the real dataset
    test_features_path = os.path.join(DATA_DIR, "test_features.npy")
    test_labels_path = os.path.join(DATA_DIR, "test_labels.npy")

    if os.path.exists(test_features_path):
        print(f"\nLoading saved test data: {test_features_path}")
        test_features = np.load(test_features_path).astype(np.float32)
        n_tests = len(test_features)
        test_labels = np.load(test_labels_path).astype(np.int64) if os.path.exists(test_labels_path) else None
    else:
        print("\nGenerating test data...")
        n_tests = 100
        test_features = np.random.randn(n_tests, 5).astype(np.float32)
        test_features = engine.preprocess(test_features)
        test_labels = None
    
    # Benchmark
    print(f"\nBenchmarking with {n_tests} samples...")
    results = engine.batch_infer(test_features)
    
    print(f"\n📊 Inference Results:")
    print(f"  Samples processed: {results['n_samples']}")
    print(f"  Anomalies detected: {results['n_anomalies']}")
    print(f"  Avg inference time: {results['avg_inference_time_ms']:.2f} ms/sample")
    print(f"  Total time: {results['total_inference_time_ms']:.2f} ms")
    print(f"  Throughput: {n_tests / (results['total_inference_time_ms'] / 1000):.1f} samples/sec")

    if test_labels is not None:
        predicted = results["anomalies"].astype(np.int64)
        accuracy = float(np.mean(predicted == test_labels))
        true_anomalies = int(np.sum(test_labels))
        detected_anomalies = int(np.sum(predicted))
        print(f"  True anomalies in test set: {true_anomalies}")
        print(f"  Detected anomalies: {detected_anomalies}")
        print(f"  Label agreement: {accuracy:.3f}")
    
    return results


if __name__ == "__main__":
    benchmark_inference()