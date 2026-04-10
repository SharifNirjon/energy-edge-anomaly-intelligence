"""
Data preprocessing for CWRU bearing dataset
Loads .mat files and extracts bearing fault signals
"""

import numpy as np
import pandas as pd
import os
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Resolve paths relative to this script's location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DEFAULT_DATA_DIR = os.path.join(PROJECT_DIR, "data", "cwru")


class CWRUDataLoader:
    def __init__(self, data_dir=None):
        if data_dir is None:
            data_dir = DEFAULT_DATA_DIR
        # Resolve to absolute path if relative
        if not os.path.isabs(data_dir):
            data_dir = os.path.join(PROJECT_DIR, data_dir)
        self.data_dir = data_dir
        
    def get_available_files(self):
        """List all .mat files in data directory"""
        mat_files = [f for f in os.listdir(self.data_dir) if f.endswith('.mat')]
        return sorted(mat_files)
    
    def load_single_mat_file(self, filename):
        """
        Load a single .mat file and extract bearing signal
        
        Args:
            filename: name of .mat file (e.g., '097.mat')
        
        Returns:
            signal: 1D array of bearing vibration data
        """
        filepath = os.path.join(self.data_dir, filename)
        
        try:
            data = loadmat(filepath)
        except Exception as e:
            raise FileNotFoundError(f"Could not load {filepath}: {e}")
        
        # Find the main signal key (usually something like 'X097_DE_time' or similar)
        # CWRU dataset keys follow pattern: X{number}_{location}_{type}
        # Locations: DE (Drive End), FE (Fan End), BA (Base)
        # Types: time, RPM
        
        signal_key = None
        for key in data.keys():
            # Skip MATLAB metadata keys
            if key.startswith('__'):
                continue
            # Look for time-domain signal
            if 'time' in key.lower() and 'DE' in key:  # Drive End preferred
                signal_key = key
                break
        
        # Fallback: just take first non-metadata key
        if signal_key is None:
            for key in data.keys():
                if not key.startswith('__'):
                    signal_key = key
                    break
        
        if signal_key is None:
            raise ValueError(f"No valid signal key found in {filename}")
        
        # Extract and flatten signal
        signal = data[signal_key].squeeze()
        
        if signal.ndim != 1:
            signal = signal.flatten()
        
        return signal, signal_key
    
    def extract_features_from_signal(self, signal, window_size=1024):
        """
        Extract time-domain features from bearing signal
        
        Args:
            signal: 1D array of vibration data
            window_size: samples per window
        
        Returns:
            features: (n_windows, 5) array with [RMS, Peak, P2P, Mean, Std]
        """
        n_windows = len(signal) // window_size
        features_list = []
        
        for i in range(n_windows):
            window = signal[i*window_size:(i+1)*window_size]
            
            # Time-domain features
            rms = np.sqrt(np.mean(window**2))
            peak = np.max(np.abs(window))
            p2p = np.max(window) - np.min(window)
            mean = np.mean(window)
            std = np.std(window)
            
            features_list.append([rms, peak, p2p, mean, std])
        
        return np.array(features_list)
    
    def load_cwru_dataset(self, use_files=None, samples_per_file=None):
        """
        Load CWRU dataset from multiple .mat files
        
        Args:
            use_files: list of filenames to use (e.g., ['097.mat', '098.mat'])
                      If None, uses all available files
            samples_per_file: max samples to use per file (None = all)
        
        Returns:
            (features, labels, file_info)
        """
        
        available_files = self.get_available_files()
        
        if len(available_files) == 0:
            raise FileNotFoundError(f"No .mat files found in {self.data_dir}")
        
        print(f"Found {len(available_files)} .mat files")
        print(f"Files: {available_files[:5]}..." if len(available_files) > 5 else f"Files: {available_files}")
        
        if use_files is None:
            # Use all files, separate normal and fault
            # Assumption: lower numbers = normal, higher numbers = faults
            normal_threshold = int(len(available_files) * 0.3)  # First 30% as normal
            use_files = available_files
        
        all_features = []
        all_labels = []
        file_info = []
        
        for idx, filename in enumerate(use_files[:20]):  # Limit to first 20 files for speed
            try:
                print(f"Loading {filename}...", end=" ")
                signal, signal_key = self.load_single_mat_file(filename)
                
                # Extract features
                features = self.extract_features_from_signal(signal, window_size=1024)
                
                if samples_per_file is not None:
                    features = features[:samples_per_file]
                
                # Label: assume files in order (early = normal, late = fault)
                # Simple heuristic: first 30% are normal (label=0), rest are faults (label=1)
                label = 0 if idx < len(available_files) * 0.3 else 1
                
                all_features.append(features)
                all_labels.extend([label] * len(features))
                file_info.append({
                    'filename': filename,
                    'signal_key': signal_key,
                    'n_samples': len(features),
                    'label': label
                })
                
                print(f"✓ ({features.shape[0]} windows, label={label})")
                
            except Exception as e:
                print(f"❌ Error: {e}")
                continue
        
        if not all_features:
            raise ValueError("No files could be loaded successfully")
        
        # Concatenate all features
        features = np.vstack(all_features)
        labels = np.array(all_labels)
        
        print(f"\n✓ Loaded {features.shape[0]} total feature vectors")
        print(f"  Normal samples: {np.sum(labels == 0)}")
        print(f"  Fault samples: {np.sum(labels == 1)}")
        
        return features, labels, file_info


def prepare_data_for_training(save_dir=None, data_source="cwru"):
    """
    Load, preprocess, and save data for training
    
    Args:
        save_dir: directory to save preprocessed data (defaults to data/cwru)
        data_source: 'cwru' or 'synthetic'
    
    Returns:
        (train_data, test_data, test_labels, timestamps)
    """
    if save_dir is None:
        save_dir = DEFAULT_DATA_DIR
    
    # Resolve to absolute path if relative
    if not os.path.isabs(save_dir):
        save_dir = os.path.join(PROJECT_DIR, save_dir)
    
    print("\n" + "="*70)
    print(f"LOADING CWRU BEARING DATA from {save_dir}")
    print("="*70)
    
    loader = CWRUDataLoader(data_dir=save_dir)
    
    try:
        # Load CWRU dataset
        features, labels, file_info = loader.load_cwru_dataset(samples_per_file=100)
        
        print(f"\n✓ Loaded features shape: {features.shape}")
        print(f"  Features: [RMS, Peak, Peak-to-Peak, Mean, Std]")
        
    except Exception as e:
        print(f"\n⚠️ Could not load CWRU data: {e}")
        print("Falling back to synthetic data...\n")
        return prepare_synthetic_data(save_dir)
    
    # Normalize
    print("\nNormalizing data...")
    scaler = StandardScaler()
    features_normalized = scaler.fit_transform(features)
    print(f"✓ Normalized shape: {features_normalized.shape}")
    
    # Save scaler
    import pickle
    with open(f"{save_dir}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print(f"✓ Scaler saved to {save_dir}/scaler.pkl")
    
    # Split: use labels from dataset
    # If we have mixed normal/fault, split by label
    normal_mask = labels == 0
    fault_mask = labels == 1
    
    n_normal = np.sum(normal_mask)
    n_fault = np.sum(fault_mask)
    
    print(f"\nData split (from labels):")
    print(f"  - Normal: {n_normal} samples")
    print(f"  - Faults: {n_fault} samples")
    
    # Training on normal, testing on mix
    train_data = features_normalized[normal_mask]
    test_data = features_normalized
    test_labels_output = labels
    
    # If not enough normal samples, use 80/20 split
    if len(train_data) < 100:
        print("\n⚠️ Not enough normal samples, using 80/20 split instead")
        split_idx = int(len(features_normalized) * 0.8)
        train_data = features_normalized[:split_idx]
        test_data = features_normalized
        test_labels_output = np.concatenate([
            np.zeros(split_idx),
            np.ones(len(features_normalized) - split_idx)
        ])
    
    print(f"\nFinal split:")
    print(f"  - Train (normal): {train_data.shape[0]} samples")
    print(f"  - Test (all): {test_data.shape[0]} samples")
    print(f"  - True anomalies in test: {int(np.sum(test_labels_output))}")
    
    # Save for training
    np.save(f"{save_dir}/train_features.npy", train_data)
    np.save(f"{save_dir}/test_features.npy", test_data)
    np.save(f"{save_dir}/test_labels.npy", test_labels_output)
    np.save(f"{save_dir}/timestamps.npy", np.arange(len(test_data)))
    
    print(f"\n✓ Data saved to {save_dir}/")
    
    return train_data, test_data, test_labels_output, np.arange(len(test_data))


def prepare_synthetic_data(save_dir=None):
    """Fallback synthetic data generation"""
    if save_dir is None:
        save_dir = os.path.join(PROJECT_DIR, "data")
    
    # Resolve to absolute path if relative
    if not os.path.isabs(save_dir):
        save_dir = os.path.join(PROJECT_DIR, save_dir)
    
    print("\n" + "="*70)
    print("GENERATING SYNTHETIC BEARING DATA (FALLBACK)")
    print("="*70)
    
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
    
    os.makedirs(save_dir, exist_ok=True)
    
    np.save(f"{save_dir}/train_features.npy", train_data)
    np.save(f"{save_dir}/test_features.npy", test_data)
    np.save(f"{save_dir}/test_labels.npy", test_labels)
    np.save(f"{save_dir}/timestamps.npy", np.arange(len(test_data)))
    
    import pickle
    with open(f"{save_dir}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    
    print(f"✓ Synthetic data generated and saved")
    
    return train_data, test_data, test_labels, np.arange(len(test_data))


if __name__ == "__main__":
    prepare_data_for_training()