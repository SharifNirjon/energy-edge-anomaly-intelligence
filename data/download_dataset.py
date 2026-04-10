"""
Download CWRU bearing dataset from Kaggle
Run once: python data/download_dataset.py
"""

import os
import subprocess

def download_cwru_kaggle():
    """Download from Kaggle using kaggle API"""
    
    print("\n" + "="*70)
    print("DOWNLOADING CWRU BEARING DATASET FROM KAGGLE")
    print("="*70 + "\n")
    
    # Create data directory
    os.makedirs("data", exist_ok=True)
    
    try:
        print("Downloading CWRU dataset (~150 MB)...")
        print("This may take 2-5 minutes...\n")
        
        # Download and extract
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", 
             "astrollama/cwru-case-western-reserve-university-dataset", 
             "-p", "data/", "--unzip"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✓ Download complete!")
            print("✓ Extraction complete!")
            
            # List downloaded files
            print("\n✓ Files in data/ folder:")
            for file in os.listdir("data"):
                print(f"    - {file}")
            
            print("\n" + "="*70)
            print("✅ CWRU DATASET READY!")
            print("="*70)
            print("\nYou can now run: python train_phase01.py\n")
            
        else:
            print(f"❌ Error: {result.stderr}")
            raise Exception("Download failed")
            
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print("\nFallback: Using synthetic data instead...")
        generate_synthetic_data()

def generate_synthetic_data():
    """Fallback to synthetic data"""
    
    print("\n" + "="*70)
    print("GENERATING SYNTHETIC BEARING DATA (FALLBACK)")
    print("="*70 + "\n")
    
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    import matplotlib.pyplot as plt
    
    # Generate data
    n_snapshots = 2048
    t = np.linspace(0, 1, n_snapshots)
    
    rms = 0.5 + 2.0 * t**2 + 0.3 * np.random.normal(0, 0.05, n_snapshots)
    peak = 1.0 + 3.0 * np.maximum(0, (t - 0.8)**2) + 0.2 * np.random.normal(0, 0.05, n_snapshots)
    p2p = 2.5 + 5.0 * t + 0.4 * np.random.normal(0, 0.05, n_snapshots)
    mean_val = 0.1 + 0.5 * t + 0.1 * np.random.normal(0, 0.05, n_snapshots)
    std = 0.3 + 1.5 * t**1.5 + 0.2 * np.random.normal(0, 0.05, n_snapshots)
    
    features = np.column_stack([rms, peak, p2p, mean_val, std])
    
    scaler = StandardScaler()
    features_normalized = scaler.fit_transform(features)
    
    split_idx = int(len(features_normalized) * 0.8)
    train_data = features_normalized[:split_idx]
    test_data = features_normalized
    test_labels = np.concatenate([
        np.zeros(split_idx),
        np.ones(len(features_normalized) - split_idx)
    ])
    
    os.makedirs("results", exist_ok=True)
    
    np.save("data/train_features.npy", train_data)
    np.save("data/test_features.npy", test_data)
    np.save("data/test_labels.npy", test_labels)
    np.save("data/timestamps.npy", np.arange(len(test_data)))
    
    import pickle
    with open("data/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    
    print(f"✓ Generated {features.shape[0]} time snapshots")
    print(f"\nData split:")
    print(f"  ✓ Train (normal): {train_data.shape[0]} samples")
    print(f"  ✓ Test (all): {test_data.shape[0]} samples")
    print(f"  ✓ True anomalies: {int(np.sum(test_labels))} samples")
    
    print("\n✅ SYNTHETIC DATA READY!")
    print("\nYou can now run: python train_phase01.py\n")

if __name__ == "__main__":
    download_cwru_kaggle()