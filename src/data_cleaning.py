"""
Data cleaning module for ATP tennis match data.
Removes invalid matches, handles missing values, and prepares data for feature engineering.
"""

import pandas as pd
import numpy as np


def clean_atp_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean ATP match data by removing invalid matches and handling missing values.

    Args:
        df: Raw ATP match data DataFrame

    Returns:
        Cleaned DataFrame
    """
    print(f"Starting with {len(df)} matches")

    df['tourney_date'] = pd.to_datetime(df['tourney_date'], format='%Y%m%d', errors='coerce')
    df = df[df['tourney_date'].notna()].copy()
    print(f"After removing invalid dates: {len(df)} matches")

    for col in ('winner_rank', 'loser_rank', 'winner_age', 'loser_age', 'winner_ht', 'loser_ht'):
        if col in df.columns:
            df[col] = df[col].replace('', np.nan)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    critical_columns = ['winner_id', 'loser_id', 'winner_name', 'loser_name']
    df = df[df[critical_columns].notna().all(axis=1)].copy()
    print(f"After removing missing winner/loser info: {len(df)} matches")

    if 'score' in df.columns:
        df = df[df['score'].notna()].copy()

    df = df[df['winner_id'] != df['loser_id']].copy()
    print(f"After removing invalid player matches: {len(df)} matches")

    if 'score' in df.columns:
        df = df[~df['score'].str.contains('WO|RET|W/O|Retired', case=False, na=False)].copy()
        print(f"After removing walkovers/retirements: {len(df)} matches")

    df = df.sort_values('tourney_date').reset_index(drop=True)

    columns_to_keep = [
        'tourney_date', 'surface', 'winner_id', 'loser_id',
        'winner_name', 'loser_name', 'winner_rank', 'loser_rank',
        'winner_age', 'loser_age', 'winner_ht', 'loser_ht', 'score',
    ]
    columns_to_keep = [col for col in columns_to_keep if col in df.columns]

    optional_columns = [
        'tourney_id', 'tourney_name', 'draw_size', 'tourney_level',
        'best_of', 'round', 'minutes', 'w_ace', 'w_df', 'w_svpt',
        'w_1stIn', 'w_1stWon', 'w_2ndWon', 'w_SvGms', 'w_bpSaved',
        'w_bpFaced', 'l_ace', 'l_df', 'l_svpt', 'l_1stIn', 'l_1stWon',
        'l_2ndWon', 'l_SvGms', 'l_bpSaved', 'l_bpFaced',
    ]
    for col in optional_columns:
        if col in df.columns and col not in columns_to_keep:
            columns_to_keep.append(col)

    df = df[columns_to_keep].copy()

    print(f"\nFinal cleaned dataset: {len(df)} matches")
    print(f"Date range: {df['tourney_date'].min()} to {df['tourney_date'].max()}")
    print(f"Columns kept: {len(columns_to_keep)}")

    return df


def validate_cleaned_data(df: pd.DataFrame) -> bool:
    """
    Validate that cleaned data meets quality requirements.

    Returns:
        True if validation passes, False otherwise
    """
    required_cols = ['tourney_date', 'winner_id', 'loser_id', 'winner_name', 'loser_name']

    checks = [
        all(col in df.columns for col in required_cols),
        df[required_cols].notna().all().all(),
        df['tourney_date'].notna().all(),
        (df['winner_id'] != df['loser_id']).all(),
    ]

    all_passed = all(checks)
    print("✓ Data validation passed" if all_passed else "✗ Data validation failed")
    return all_passed


if __name__ == "__main__":
    from data_loader import load_all_atp_data

    print("Loading and cleaning ATP data...")
    df_raw = load_all_atp_data(1981, 2024)
    df_clean = clean_atp_data(df_raw)
    validate_cleaned_data(df_clean)

    output_path = "data/processed/cleaned_atp_matches.csv"
    df_clean.to_csv(output_path, index=False)
    print(f"\nCleaned data saved to: {output_path}")
