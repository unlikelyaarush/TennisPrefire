"""
Evaluation and visualization module for tennis match prediction model.
Provides feature importance analysis, confusion matrix visualization, and tree visualization.
"""

import os

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend to avoid display issues on Windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from typing import List

warnings.filterwarnings('ignore', category=UserWarning)


def plot_feature_importance(importances_df: pd.DataFrame, save_path: str = "feature_importance.png"):
    """
    Plot feature importances as a horizontal bar chart.

    Args:
        importances_df: DataFrame with 'feature' and 'importance' columns (sorted descending)
        save_path: Path to save the plot
    """
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(importances_df)), importances_df['importance'])
    plt.yticks(range(len(importances_df)), importances_df['feature'])
    plt.xlabel('Importance', fontsize=12)
    plt.title('Random Forest Feature Importances', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Feature importance plot saved to: {save_path}")
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, save_path: str = "confusion_matrix.png"):
    """
    Plot confusion matrix as a heatmap.

    Args:
        cm: Confusion matrix array
        save_path: Path to save the plot
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Player1 Loses', 'Player1 Wins'],
                yticklabels=['Player1 Loses', 'Player1 Wins'])
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix plot saved to: {save_path}")
    plt.close()


def plot_decision_tree_sample(
    model: RandomForestClassifier,
    feature_cols: List[str],
    tree_index: int = 0,
    max_depth: int = 4,
    save_path: str = "decision_tree_sample.png",
):
    """
    Visualize a sample decision tree from the Random Forest.

    Args:
        model: Trained Random Forest model
        feature_cols: List of feature column names
        tree_index: Index of tree to visualize (default: 0)
        max_depth: Maximum depth to display (default: 4)
        save_path: Path to save the plot
    """
    n_features = len(model.feature_importances_)
    feature_names = feature_cols[:n_features]

    plt.figure(figsize=(20, 12))
    plot_tree(
        model.estimators_[tree_index],
        feature_names=feature_names,
        filled=True,
        max_depth=max_depth,
        fontsize=8,
        rounded=True,
        precision=2,
    )
    plt.title(
        f'Sample Decision Tree (Tree #{tree_index}, Max Depth: {max_depth})',
        fontsize=14, fontweight='bold',
    )
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Decision tree sample plot saved to: {save_path}")
    plt.close()


def print_feature_importance_table(importances_df: pd.DataFrame):
    """Print feature importance table to stdout."""
    print("\n" + "="*50)
    print("FEATURE IMPORTANCES")
    print("="*50)
    print(importances_df.to_string(index=False))
    print("="*50 + "\n")


if __name__ == "__main__":
    print("This module provides evaluation and visualization functions.")
    print("Import and use these functions from main.py or other modules.")
