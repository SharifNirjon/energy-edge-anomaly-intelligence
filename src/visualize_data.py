"""
Visualize preprocessed bearing dataset
Plots feature distributions and comparisons between normal/fault samples
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle

# Resolve paths relative to this script's location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data", "cwru")

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)


def load_data():
    """Load preprocessed features and labels"""
    train_features = np.load(os.path.join(DATA_DIR, "train_features.npy"))
    test_features = np.load(os.path.join(DATA_DIR, "test_features.npy"))
    test_labels = np.load(os.path.join(DATA_DIR, "test_labels.npy"))
    
    with open(os.path.join(DATA_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    
    return train_features, test_features, test_labels, scaler


def plot_feature_distributions(test_features, test_labels):
    """Plot distributions of each feature for normal vs fault samples"""
    feature_names = ["RMS", "Peak", "Peak-to-Peak", "Mean", "Std"]
    normal_mask = test_labels == 0
    fault_mask = test_labels == 1
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    axes = axes.flatten()
    
    for idx, name in enumerate(feature_names):
        ax = axes[idx]
        
        ax.hist(test_features[normal_mask, idx], bins=30, alpha=0.6, label="Normal", color="green")
        ax.hist(test_features[fault_mask, idx], bins=30, alpha=0.6, label="Fault", color="red")
        
        ax.set_xlabel(name)
        ax.set_ylabel("Frequency")
        ax.set_title(f"Distribution of {name}")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide the last subplot
    axes[-1].axis("off")
    
    plt.tight_layout()
    save_path = os.path.join(DATA_DIR, "feature_distributions.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"✓ Saved feature distribution plot to {save_path}")
    plt.close()


def plot_feature_scatter(test_features, test_labels):
    """Create scatter plots of feature pairs"""
    feature_names = ["RMS", "Peak", "Peak-to-Peak", "Mean", "Std"]
    normal_mask = test_labels == 0
    fault_mask = test_labels == 1
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    pairs = [(0, 1), (0, 4), (1, 4), (2, 3)]
    
    for plot_idx, (feat_i, feat_j) in enumerate(pairs):
        ax = axes[plot_idx]
        
        ax.scatter(test_features[normal_mask, feat_i], test_features[normal_mask, feat_j],
                  alpha=0.6, s=30, label="Normal", color="green")
        ax.scatter(test_features[fault_mask, feat_i], test_features[fault_mask, feat_j],
                  alpha=0.6, s=30, label="Fault", color="red")
        
        ax.set_xlabel(feature_names[feat_i])
        ax.set_ylabel(feature_names[feat_j])
        ax.set_title(f"{feature_names[feat_i]} vs {feature_names[feat_j]}")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(DATA_DIR, "feature_scatter.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"✓ Saved scatter plot to {save_path}")
    plt.close()


def plot_boxplots(test_features, test_labels):
    """Create boxplots comparing normal vs fault for each feature"""
    feature_names = ["RMS", "Peak", "Peak-to-Peak", "Mean", "Std"]
    normal_mask = test_labels == 0
    fault_mask = test_labels == 1
    
    fig, axes = plt.subplots(1, 5, figsize=(18, 5))
    
    for idx, name in enumerate(feature_names):
        ax = axes[idx]
        
        data_to_plot = [test_features[normal_mask, idx], test_features[fault_mask, idx]]
        bp = ax.boxplot(data_to_plot, labels=["Normal", "Fault"], patch_artist=True)
        
        # Color the boxes
        colors = ["green", "red"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        
        ax.set_ylabel(name)
        ax.set_title(f"{name} Comparison")
        ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    save_path = os.path.join(DATA_DIR, "feature_boxplots.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"✓ Saved boxplot to {save_path}")
    plt.close()


def print_statistics(train_features, test_features, test_labels):
    """Print summary statistics"""
    feature_names = ["RMS", "Peak", "Peak-to-Peak", "Mean", "Std"]
    normal_mask = test_labels == 0
    fault_mask = test_labels == 1
    
    print("\n" + "="*70)
    print("DATA STATISTICS")
    print("="*70)
    
    print(f"\nTrain set shape: {train_features.shape} (all normal samples)")
    print(f"Test set shape: {test_features.shape}")
    print(f"  - Normal samples: {np.sum(normal_mask)}")
    print(f"  - Fault samples: {np.sum(fault_mask)}")
    
    print(f"\nFeature Statistics (Test Set):")
    print("-" * 70)
    print(f"{'Feature':<20} {'Normal Mean':<15} {'Fault Mean':<15} {'Difference':<15}")
    print("-" * 70)
    
    for idx, name in enumerate(feature_names):
        normal_mean = np.mean(test_features[normal_mask, idx])
        fault_mean = np.mean(test_features[fault_mask, idx])
        diff = fault_mean - normal_mean
        
        print(f"{name:<20} {normal_mean:>14.4f} {fault_mean:>14.4f} {diff:>14.4f}")
    
    print("\nFeature Ranges:")
    print("-" * 70)
    for idx, name in enumerate(feature_names):
        min_val = np.min(test_features[:, idx])
        max_val = np.max(test_features[:, idx])
        print(f"{name:<20} [{min_val:>10.4f}, {max_val:>10.4f}]")


if __name__ == "__main__":
    print(f"Loading data from {DATA_DIR}...\n")
    
    train_features, test_features, test_labels, scaler = load_data()
    
    print_statistics(train_features, test_features, test_labels)
    
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    
    plot_feature_distributions(test_features, test_labels)
    plot_feature_scatter(test_features, test_labels)
    plot_boxplots(test_features, test_labels)
    
    print("\n✓ All visualizations saved to data/cwru/")
