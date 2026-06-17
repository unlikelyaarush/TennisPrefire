"""
Diagnostic utilities to analyze data quality and feature performance.
"""

import pandas as pd
import numpy as np


def analyze_feature_quality(df: pd.DataFrame, feature_cols: list):
    """
    Analyze the quality and completeness of features.

    Args:
        df: DataFrame with features
        feature_cols: List of feature column names to analyze

    Returns:
        DataFrame with quality statistics (numeric values for programmatic use)
    """
    print("\n" + "="*70)
    print("FEATURE QUALITY ANALYSIS")
    print("="*70)

    results = []
    for col in feature_cols:
        if col in df.columns:
            missing_pct = (df[col].isna().sum() / len(df)) * 100
            zero_pct = ((df[col] == 0).sum() / len(df)) * 100
            mean_val = df[col].mean()
            std_val = df[col].std()

            results.append({
                'Feature': col,
                'Missing %': round(missing_pct, 2),
                'Zero %': round(zero_pct, 2),
                'Mean': round(mean_val, 4),
                'Std': round(std_val, 4),
                'Min': round(df[col].min(), 4),
                'Max': round(df[col].max(), 4),
            })
        else:
            results.append({
                'Feature': col,
                'Missing %': None,
                'Zero %': None,
                'Mean': None,
                'Std': None,
                'Min': None,
                'Max': None,
            })

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    print("="*70 + "\n")

    return results_df


def check_data_distribution(df: pd.DataFrame, split_date: str = '2024-01-01'):
    """
    Check the distribution of data before and after split date.
    Works on a copy of the DataFrame to avoid mutating the caller's data.
    """
    df = df.copy()
    df['tourney_date'] = pd.to_datetime(df['tourney_date'])
    split = pd.to_datetime(split_date)

    train_df = df[df['tourney_date'] < split]
    test_df = df[df['tourney_date'] >= split]

    print("\n" + "="*70)
    print("DATA DISTRIBUTION ANALYSIS")
    print("="*70)
    print(f"Train set: {len(train_df)} matches ({len(train_df)/len(df)*100:.2f}%)")
    print(f"  Date range: {train_df['tourney_date'].min()} to {train_df['tourney_date'].max()}")
    print(f"Test set: {len(test_df)} matches ({len(test_df)/len(df)*100:.2f}%)")
    if len(test_df) > 0:
        print(f"  Date range: {test_df['tourney_date'].min()} to {test_df['tourney_date'].max()}")
    else:
        print("  WARNING: Test set is empty!")
    print("="*70 + "\n")


if __name__ == "__main__":
    print("Diagnostic utilities for tennis match prediction")
