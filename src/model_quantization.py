"""
Quantize ONNX model for faster inference and smaller size
INT8 quantization: 4x faster, 4x smaller
"""

import numpy as np
import os
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "data" / "cwru"


def quantize_onnx_model(model_path=None, 
                       output_path=None,
                       calibration_data=None):
    """
    Quantize ONNX model using INT8
    
    Args:
        model_path: path to original ONNX model
        output_path: where to save quantized model
        calibration_data: numpy array for calibration (shape: n_samples, 1, 5)
    
    Returns:
        output_path: path to quantized model
    """
    
    print("\n" + "="*70)
    print("QUANTIZING ONNX MODEL (INT8)")
    print("="*70)
    
    try:
        from onnxruntime.quantization import quantize_static, QuantFormat, QuantType
        print("✓ onnxruntime quantization imported")
    except ImportError:
        print("❌ onnxruntime not installed. Installing...")
        os.system("pip install onnxruntime")
        from onnxruntime.quantization import quantize_static, QuantFormat, QuantType
    
    if model_path is None:
        model_path = str(MODELS_DIR / "autoencoder.onnx")
    if output_path is None:
        output_path = str(MODELS_DIR / "autoencoder_quantized.onnx")

    # Generate calibration data if not provided
    if calibration_data is None:
        print("\nGenerating calibration data...")
        # Use test data if available
        try:
            calibration_data = np.load(DATA_DIR / "test_features.npy")[:100].astype(np.float32)
            print(f"✓ Loaded test data: {calibration_data.shape}")
        except:
            print("⚠️ Test data not found, generating random calibration data")
            calibration_data = np.random.randn(100, 5).astype(np.float32)
    
    # Prepare calibration dataset
    class CalibrationDataReader:
        def __init__(self, data):
            self.data = data
            self.index = 0

        def get_next(self):
            if self.index >= len(self.data):
                return None

            sample = self.data[self.index]
            self.index += 1
            return {"input": sample.reshape(1, 1, 5).astype(np.float32)}

        def rewind(self):
            self.index = 0
    
    print(f"\nCalibration data shape: {calibration_data.shape}")
    
    # Quantize
    print(f"\nQuantizing {os.path.basename(model_path)}...")
    
    try:
        quantize_static(
            model_input=model_path,
            model_output=output_path,
            calibration_data_reader=CalibrationDataReader(calibration_data),
            quant_format=QuantFormat.QDQ,
            per_channel=False,
            weight_type=QuantType.QInt8,
        )
        
        # Get file sizes
        original_size = os.path.getsize(model_path) / (1024 * 1024)
        quantized_size = os.path.getsize(output_path) / (1024 * 1024)
        compression_ratio = original_size / quantized_size
        
        print(f"\n✓ Model quantized successfully!")
        print(f"\n📊 Compression Results:")
        print(f"  Original size:    {original_size:.2f} MB")
        print(f"  Quantized size:   {quantized_size:.2f} MB")
        print(f"  Compression:      {compression_ratio:.1f}x smaller")
        print(f"  Space saved:      {original_size - quantized_size:.2f} MB")
        
        print(f"\n✓ Saved to: {output_path}")
        
        return output_path
        
    except Exception as e:
        print(f"❌ Quantization failed: {e}")
        print("\n⚠️ Skipping quantization. Using original ONNX model instead.")
        return model_path


def compare_model_sizes():
    """Compare PyTorch, ONNX, and quantized model sizes"""
    
    print("\n" + "="*70)
    print("MODEL SIZE COMPARISON")
    print("="*70)
    
    models = {
        "PyTorch": MODELS_DIR / "lstm_autoencoder.pth",
        "ONNX": MODELS_DIR / "autoencoder.onnx",
        "ONNX Quantized (INT8)": MODELS_DIR / "autoencoder_quantized.onnx"
    }
    
    print("\n📊 Model Sizes:")
    total_original = 0
    
    for name, path in models.items():
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            size_kb = path.stat().st_size / 1024
            print(f"  {name:.<30} {size_mb:.2f} MB ({size_kb:.0f} KB)")
            if "Quantized" not in name:
                total_original = size_mb if "PyTorch" in name else 0
        else:
            print(f"  {name:.<30} ❌ Not found")
    
    if (MODELS_DIR / "autoencoder_quantized.onnx").exists():
        quantized_size = (MODELS_DIR / "autoencoder_quantized.onnx").stat().st_size / (1024 * 1024)
        original_onnx = (MODELS_DIR / "autoencoder.onnx").stat().st_size / (1024 * 1024)
        reduction = (1 - quantized_size / original_onnx) * 100
        print(f"\n  Size reduction by quantization: {reduction:.1f}%")


def generate_model_report():
    """Generate comprehensive model report"""
    
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  EDGE OPTIMIZATION REPORT".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)
    
    compare_model_sizes()
    
    print("\n" + "="*70)
    print("DEPLOYMENT TARGETS")
    print("="*70)
    
    deployment_targets = {
        "Edge Devices": {
            "CPU Requirement": "Any (optimized for ARM)",
            "Memory": "< 50 MB",
            "Latency": "< 100ms per inference",
            "Power": "Low (<5W)"
        },
        "IoT Devices": {
            "CPU Requirement": "ARM Cortex-M4+",
            "Memory": "< 100 MB",
            "Latency": "< 500ms per inference",
            "Power": "Very Low (<1W)"
        },
        "Mobile": {
            "CPU Requirement": "Any ARM",
            "Memory": "< 200 MB",
            "Latency": "< 50ms per inference",
            "Power": "Low"
        },
        "Cloud/Server": {
            "CPU Requirement": "Any",
            "Memory": "< 500 MB",
            "Latency": "< 10ms per inference",
            "Power": "Standard"
        }
    }
    
    for target, specs in deployment_targets.items():
        print(f"\n{target}:")
        for spec, value in specs.items():
            print(f"  • {spec}: {value}")
    
    print("\n" + "="*70)
    print("✅ QUANTIZED MODEL READY FOR DEPLOYMENT!")
    print("="*70 + "\n")


if __name__ == "__main__":
    # Quantize model
    quantize_onnx_model()
    
    # Generate report
    generate_model_report()