"""
Export PyTorch LSTM Autoencoder to ONNX format
For edge deployment on IoT devices and embedded systems
"""

import torch
import numpy as np
import os


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DEFAULT_MODEL_PATH = os.path.join(PROJECT_DIR, "models", "lstm_autoencoder.pth")
DEFAULT_ONNX_PATH = os.path.join(PROJECT_DIR, "models", "autoencoder.onnx")


class ONNXExporter:
    """Export and optimize models for edge deployment"""
    
    def __init__(self, model, model_path=DEFAULT_MODEL_PATH):
        """
        Args:
            model: PyTorch model
            model_path: path to saved model weights
        """
        self.model = model
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load weights
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
    
    def export_to_onnx(self, output_path=DEFAULT_ONNX_PATH, opset_version=11):
        """
        Export PyTorch model to ONNX format
        
        Args:
            output_path: where to save ONNX model
            opset_version: ONNX opset version (11 = PyTorch 1.8+, 14 = PyTorch 1.13+)
        
        Returns:
            onnx_model_path: path to saved ONNX model
        """
        
        print("\n" + "="*70)
        print("EXPORTING TO ONNX FORMAT")
        print("="*70)
        
        # Create dummy input
        # Shape: (batch_size=1, seq_len=1, input_dim=5)
        dummy_input = torch.randn(1, 1, 5, device=self.device)
        
        print(f"\n📊 Input shape: {dummy_input.shape}")
        print(f"   (batch_size=1, seq_len=1, features=5)")
        
        # Export
        try:
            torch.onnx.export(
                self.model,
                dummy_input,
                output_path,
                input_names=['input'],
                output_names=['reconstruction', 'latent'],
                opset_version=opset_version,
                do_constant_folding=True,
                verbose=False
            )
            
            print(f"\n✓ Model exported to: {output_path}")
            
            # Get file size
            file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f"  File size: {file_size_mb:.2f} MB")
            
            return output_path
            
        except Exception as e:
            print(f"❌ Export failed: {e}")
            raise
    
    def verify_onnx(self, onnx_path=DEFAULT_ONNX_PATH, test_input=None):
        """
        Verify ONNX model produces same output as PyTorch
        
        Args:
            onnx_path: path to ONNX model
            test_input: test input array (shape: 1, 5)
        
        Returns:
            comparison_results: dict with comparison stats
        """
        
        print("\n" + "="*70)
        print("VERIFYING ONNX MODEL")
        print("="*70)
        
        try:
            import onnx
            import onnxruntime as ort
        except ImportError:
            print("❌ onnxruntime not installed. Installing...")
            os.system("pip install onnxruntime onnx")
            import onnx
            import onnxruntime as ort
        
        # Load ONNX model
        print(f"\n📂 Loading ONNX model: {onnx_path}")
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("✓ ONNX model is valid")
        
        # Create ONNX Runtime session, preferring CUDA when available
        available_providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in available_providers:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            print("✓ ONNX Runtime CUDAExecutionProvider available")
        else:
            providers = ["CPUExecutionProvider"]
            print("⚠️  ONNX Runtime CUDAExecutionProvider not available, using CPU")

        sess = ort.InferenceSession(onnx_path, providers=providers)
        
        # Generate test input if not provided
        if test_input is None:
            test_input = np.random.randn(1, 5).astype(np.float32)
        
        # PyTorch inference
        with torch.no_grad():
            pt_input = torch.from_numpy(test_input).unsqueeze(1).to(self.device)  # (1, 1, 5)
            pt_recon, pt_latent = self.model(pt_input)
            pt_recon = pt_recon.cpu().numpy()
            pt_latent = pt_latent.cpu().numpy()
        
        # ONNX inference
        onnx_input = {"input": test_input.reshape(1, 1, 5).astype(np.float32)}
        onnx_recon, onnx_latent = sess.run(None, onnx_input)
        
        # Compare outputs
        recon_diff = np.abs(pt_recon - onnx_recon).mean()
        latent_diff = np.abs(pt_latent - onnx_latent).mean()
        
        print(f"\n📊 Output Comparison:")
        print(f"  Reconstruction MAE: {recon_diff:.8f}")
        print(f"  Latent MAE: {latent_diff:.8f}")
        
        if recon_diff < 1e-4 and latent_diff < 1e-4:
            print("\n✅ ONNX model matches PyTorch! (Difference < 1e-4)")
        else:
            print(f"\n⚠️  ONNX outputs differ by ~{recon_diff:.2e}")
        
        return {
            "recon_diff": float(recon_diff),
            "latent_diff": float(latent_diff),
            "onnx_valid": True
        }


def export_and_verify(model_class, model_path="models/lstm_autoencoder.pth"):
    """
    Complete export and verification pipeline
    """
    
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  PHASE 2: EDGE OPTIMIZATION - ONNX EXPORT".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)
    
    # Initialize exporter
    exporter = ONNXExporter(model_class, model_path)
    
    # Export to ONNX
    onnx_path = exporter.export_to_onnx(output_path=DEFAULT_ONNX_PATH)
    
    # Verify
    comparison = exporter.verify_onnx(onnx_path)
    
    print("\n" + "="*70)
    print("✅ ONNX EXPORT COMPLETE!")
    print("="*70)
    print(f"\n📁 Output files:")
    print(f"  ✓ models/autoencoder.onnx ({os.path.getsize(onnx_path) / (1024*1024):.2f} MB)")
    print(f"  ✓ Ready for edge deployment!")
    
    return onnx_path, comparison


if __name__ == "__main__":
    from lstm_autoencoder import LSTMAutoencoder
    
    model = LSTMAutoencoder(input_dim=5, latent_dim=2, hidden_dim=32)
    export_and_verify(model)