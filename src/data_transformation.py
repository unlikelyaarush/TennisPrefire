"""
Data transformation module for preparing data for classification.
Randomly assigns winner/loser to Player1/Player2 positions to prevent model bias.
Also provides advanced feature engineering applied after the classification transform.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple


def transform_for_classification(df: pd.DataFrame, random_seed: int = 42,
                                 min_matches_per_player: int = 5,
                                 swap_mask: np.ndarray = None,
                                 verbose: bool = True) -> pd.DataFrame:
    """
    Transform match data for binary classification.
    Randomly assigns winner/loser to Player1/Player2 positions (50/50 split).

    Args:
        df: DataFrame with engineered features
        random_seed: Random seed for reproducibility
        swap_mask: Optional boolean array (len == len(df)).  When True, winner and
                   loser are swapped so P1 = loser.  Pass
                   ``np.zeros(len(df), dtype=bool)`` to fix P1 = winner (for
                   prediction) or supply your own mask.  If None a random 50/50
                   mask is generated with random_seed.
        verbose: Print progress/stats (default True; set False for prediction)

    Returns:
        DataFrame with Player1/Player2 features and target variable
    """
    if verbose:
        print("Transforming data for classification...")

    if swap_mask is None:
        np.random.seed(random_seed)
        swap_mask = np.random.random(len(df)) > 0.5

    transformed_df = pd.DataFrame()

    transformed_df['tourney_date'] = df['tourney_date'].values
    transformed_df['surface'] = df['surface'].values

    transformed_df['p1_elo'] = np.where(swap_mask, df['loser_elo'], df['winner_elo'])
    transformed_df['p2_elo'] = np.where(swap_mask, df['winner_elo'], df['loser_elo'])
    transformed_df['p1_surface_elo'] = np.where(swap_mask, df['loser_surface_elo'], df['winner_surface_elo'])
    transformed_df['p2_surface_elo'] = np.where(swap_mask, df['winner_surface_elo'], df['loser_surface_elo'])

    transformed_df['elo_diff'] = transformed_df['p1_elo'] - transformed_df['p2_elo']
    transformed_df['surface_elo_diff'] = transformed_df['p1_surface_elo'] - transformed_df['p2_surface_elo']

    if 'winner_rank' in df.columns and 'loser_rank' in df.columns:
        winner_rank_clean = df['winner_rank'].fillna(1000)
        loser_rank_clean = df['loser_rank'].fillna(1000)
        transformed_df['p1_rank'] = np.where(swap_mask, loser_rank_clean, winner_rank_clean)
        transformed_df['p2_rank'] = np.where(swap_mask, winner_rank_clean, loser_rank_clean)
        transformed_df['rank_diff'] = transformed_df['p2_rank'] - transformed_df['p1_rank']
    else:
        transformed_df['rank_diff'] = 0
        transformed_df['p1_rank'] = 500
        transformed_df['p2_rank'] = 500
        if verbose:
            print("Warning: Ranking data not available, setting rank_diff to 0")

    if 'winner_age' in df.columns and 'loser_age' in df.columns:
        median_age = df[['winner_age', 'loser_age']].stack().median()
        winner_age_clean = df['winner_age'].fillna(median_age).infer_objects(copy=False)
        loser_age_clean  = df['loser_age'].fillna(median_age).infer_objects(copy=False)
        transformed_df['p1_age'] = np.where(swap_mask, loser_age_clean, winner_age_clean)
        transformed_df['p2_age'] = np.where(swap_mask, winner_age_clean, loser_age_clean)
        transformed_df['age_diff'] = transformed_df['p1_age'] - transformed_df['p2_age']
    else:
        transformed_df['age_diff'] = 0
        if verbose:
            print("Warning: Age data not available, setting age_diff to 0")

    if 'winner_ht' in df.columns and 'loser_ht' in df.columns:
        median_ht = df[['winner_ht', 'loser_ht']].stack().median()
        if pd.isna(median_ht):
            median_ht = 185
        winner_ht_clean = df['winner_ht'].fillna(median_ht)
        loser_ht_clean = df['loser_ht'].fillna(median_ht)
        transformed_df['p1_ht'] = np.where(swap_mask, loser_ht_clean, winner_ht_clean)
        transformed_df['p2_ht'] = np.where(swap_mask, winner_ht_clean, loser_ht_clean)
        transformed_df['height_diff'] = transformed_df['p1_ht'] - transformed_df['p2_ht']
    else:
        transformed_df['height_diff'] = 0
        if verbose:
            print("Warning: Height data not available, setting height_diff to 0")

    transformed_df['h2h_wins'] = np.where(
        swap_mask, df['loser_h2h_wins'], df['winner_h2h_wins']
    )
    transformed_df['h2h_losses'] = np.where(
        swap_mask, df['loser_h2h_losses'], df['winner_h2h_losses']
    )
    transformed_df['h2h_diff'] = transformed_df['h2h_wins'] - transformed_df['h2h_losses']

    transformed_df['p1_recent_form'] = np.where(swap_mask, df['loser_recent_form'], df['winner_recent_form'])
    transformed_df['p2_recent_form'] = np.where(swap_mask, df['winner_recent_form'], df['loser_recent_form'])

    transformed_df['p1_total_matches'] = np.where(swap_mask, df['loser_total_matches'], df['winner_total_matches'])
    transformed_df['p2_total_matches'] = np.where(swap_mask, df['winner_total_matches'], df['loser_total_matches'])

    if 'winner_win_streak' in df.columns:
        transformed_df['p1_win_streak'] = np.where(swap_mask, df['loser_win_streak'], df['winner_win_streak'])
        transformed_df['p2_win_streak'] = np.where(swap_mask, df['winner_win_streak'], df['loser_win_streak'])
        transformed_df['p1_loss_streak'] = np.where(swap_mask, df['loser_loss_streak'], df['winner_loss_streak'])
        transformed_df['p2_loss_streak'] = np.where(swap_mask, df['winner_loss_streak'], df['loser_loss_streak'])
        transformed_df['win_streak_diff'] = transformed_df['p1_win_streak'] - transformed_df['p2_win_streak']
        transformed_df['loss_streak_diff'] = transformed_df['p1_loss_streak'] - transformed_df['p2_loss_streak']
    else:
        transformed_df['win_streak_diff'] = 0
        transformed_df['loss_streak_diff'] = 0

    if 'winner_surface_win_rate' in df.columns:
        transformed_df['p1_surface_win_rate'] = np.where(swap_mask, df['loser_surface_win_rate'], df['winner_surface_win_rate'])
        transformed_df['p2_surface_win_rate'] = np.where(swap_mask, df['winner_surface_win_rate'], df['loser_surface_win_rate'])
        transformed_df['surface_win_rate_diff'] = transformed_df['p1_surface_win_rate'] - transformed_df['p2_surface_win_rate']
    else:
        transformed_df['surface_win_rate_diff'] = 0

    if 'winner_blended_surface_elo' in df.columns:
        transformed_df['p1_blended_surface_elo'] = np.where(
            swap_mask, df['loser_blended_surface_elo'], df['winner_blended_surface_elo']
        )
        transformed_df['p2_blended_surface_elo'] = np.where(
            swap_mask, df['winner_blended_surface_elo'], df['loser_blended_surface_elo']
        )
        transformed_df['blended_surface_elo_diff'] = (
            transformed_df['p1_blended_surface_elo'] - transformed_df['p2_blended_surface_elo']
        )
        transformed_df['p1_surface_matches'] = np.where(
            swap_mask, df['loser_surface_matches'], df['winner_surface_matches']
        )
        transformed_df['p2_surface_matches'] = np.where(
            swap_mask, df['winner_surface_matches'], df['loser_surface_matches']
        )

    if 'winner_days_since_last_match' in df.columns:
        transformed_df['p1_days_since_last_match'] = np.where(swap_mask, df['loser_days_since_last_match'], df['winner_days_since_last_match'])
        transformed_df['p2_days_since_last_match'] = np.where(swap_mask, df['winner_days_since_last_match'], df['loser_days_since_last_match'])
        transformed_df['days_since_last_match_diff'] = transformed_df['p1_days_since_last_match'] - transformed_df['p2_days_since_last_match']
    else:
        transformed_df['days_since_last_match_diff'] = 0

    if 'winner_ace_rate' in df.columns:
        transformed_df['p1_ace_rate'] = np.where(swap_mask, df['loser_ace_rate'], df['winner_ace_rate'])
        transformed_df['p2_ace_rate'] = np.where(swap_mask, df['winner_ace_rate'], df['loser_ace_rate'])
        transformed_df['ace_rate_diff'] = transformed_df['p1_ace_rate'] - transformed_df['p2_ace_rate']

        transformed_df['p1_df_rate'] = np.where(swap_mask, df['loser_df_rate'], df['winner_df_rate'])
        transformed_df['p2_df_rate'] = np.where(swap_mask, df['winner_df_rate'], df['loser_df_rate'])
        transformed_df['df_rate_diff'] = transformed_df['p1_df_rate'] - transformed_df['p2_df_rate']

        transformed_df['p1_first_serve_pct'] = np.where(swap_mask, df['loser_first_serve_pct'], df['winner_first_serve_pct'])
        transformed_df['p2_first_serve_pct'] = np.where(swap_mask, df['winner_first_serve_pct'], df['loser_first_serve_pct'])
        transformed_df['first_serve_pct_diff'] = transformed_df['p1_first_serve_pct'] - transformed_df['p2_first_serve_pct']

        transformed_df['p1_first_serve_won_pct'] = np.where(swap_mask, df['loser_first_serve_won_pct'], df['winner_first_serve_won_pct'])
        transformed_df['p2_first_serve_won_pct'] = np.where(swap_mask, df['winner_first_serve_won_pct'], df['loser_first_serve_won_pct'])
        transformed_df['first_serve_won_pct_diff'] = transformed_df['p1_first_serve_won_pct'] - transformed_df['p2_first_serve_won_pct']

        transformed_df['p1_bp_conversion_pct'] = np.where(swap_mask, df['loser_bp_conversion_pct'], df['winner_bp_conversion_pct'])
        transformed_df['p2_bp_conversion_pct'] = np.where(swap_mask, df['winner_bp_conversion_pct'], df['loser_bp_conversion_pct'])
        transformed_df['bp_conversion_pct_diff'] = transformed_df['p1_bp_conversion_pct'] - transformed_df['p2_bp_conversion_pct']
    else:
        transformed_df['ace_rate_diff'] = 0
        transformed_df['df_rate_diff'] = 0
        transformed_df['first_serve_pct_diff'] = 0
        transformed_df['first_serve_won_pct_diff'] = 0
        transformed_df['bp_conversion_pct_diff'] = 0

    if 'best_of' in df.columns:
        transformed_df['best_of'] = df['best_of'].values
        transformed_df['is_best_of_5'] = (df['best_of'] == 5).astype(int).values
    else:
        transformed_df['is_best_of_5'] = 0

    if 'round' in df.columns:
        round_mapping = {
            'F': 7, 'SF': 6, 'QF': 5, 'R16': 4, 'R32': 3, 'R64': 2, 'R128': 1, 'RR': 3
        }
        transformed_df['round_encoded'] = df['round'].map(round_mapping).fillna(3).values
    else:
        transformed_df['round_encoded'] = 3

    if 'minutes' in df.columns:
        median_minutes = df['minutes'].median()
        fill_val = median_minutes if pd.notna(median_minutes) else 120
        transformed_df['match_minutes'] = df['minutes'].fillna(fill_val).values
    else:
        transformed_df['match_minutes'] = 120

    if 'tourney_level' in df.columns:
        transformed_df['tourney_level'] = df['tourney_level'].values

    transformed_df['target'] = (~swap_mask).astype(int)

    transformed_df['p1_id'] = np.where(swap_mask, df['loser_id'], df['winner_id'])
    transformed_df['p2_id'] = np.where(swap_mask, df['winner_id'], df['loser_id'])
    transformed_df['p1_name'] = np.where(swap_mask, df['loser_name'], df['winner_name'])
    transformed_df['p2_name'] = np.where(swap_mask, df['winner_name'], df['loser_name'])

    if verbose:
        print(f"Transformation complete. Target distribution:")
        print(f"  Player1 wins: {transformed_df['target'].sum()} ({transformed_df['target'].mean():.2%})")
        print(f"  Player1 losses: {(~transformed_df['target'].astype(bool)).sum()} ({1 - transformed_df['target'].mean():.2%})")

    return transformed_df


def get_feature_columns() -> List[str]:
    """Return list of base feature column names for model training."""
    base_features = [
        'elo_diff',
        'surface_elo_diff',
        'rank_diff',
        'age_diff',
        'height_diff',
        'h2h_diff',
        'p1_recent_form',
        'p2_recent_form',
        'p1_elo',
        'p2_elo',
        'p1_surface_elo',
        'p2_surface_elo',
        'p1_total_matches',
        'p2_total_matches',
    ]

    optional_features = [
        'win_streak_diff',
        'loss_streak_diff',
        'surface_win_rate_diff',
        'days_since_last_match_diff',
        'ace_rate_diff',
        'df_rate_diff',
        'first_serve_pct_diff',
        'first_serve_won_pct_diff',
        'bp_conversion_pct_diff',
        'is_best_of_5',
        'round_encoded',
        'match_minutes',
        # New: surface-confidence-adjusted ELO and surface experience
        'blended_surface_elo_diff',
        'p1_blended_surface_elo',
        'p2_blended_surface_elo',
        'p1_surface_matches',
        'p2_surface_matches',
    ]

    return base_features + optional_features


def get_advanced_feature_columns() -> List[str]:
    """Return list of advanced (engineered) feature column names added by add_advanced_features."""
    return [
        'elo_diff_squared', 'surface_elo_diff_squared', 'elo_ratio', 'surface_elo_ratio',
        'p1_combined_elo', 'p2_combined_elo', 'combined_elo_diff', 'form_diff', 'experience_diff',
        'p1_surface_specialization', 'p2_surface_specialization', 'surface_specialization_diff',
        'p1_elo_momentum', 'p2_elo_momentum', 'elo_momentum_diff',
        'rank_ratio', 'rank_product', 'age_ratio', 'age_sum',
        'height_ratio', 'height_sum', 'experience_ratio', 'form_product', 'form_sum',
        'elo_diff_abs', 'surface_elo_diff_abs', 'elo_form_interaction', 'elo_experience_interaction',
        'is_grand_slam', 'is_masters', 'is_atp250', 'is_atp500',
    ]


def add_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add comprehensive engineered features on top of the classification-transformed DataFrame.
    Only fills NaN in the newly added columns to avoid corrupting existing data.
    """
    df = df.copy()
    existing_cols = set(df.columns)

    if 'tourney_level' in df.columns:
        df['is_grand_slam'] = (df['tourney_level'].astype(str) == 'G').astype(int)
        df['is_masters'] = (df['tourney_level'].astype(str) == 'M').astype(int)
        df['is_atp250'] = (df['tourney_level'].astype(str) == '250').astype(int)
        df['is_atp500'] = (df['tourney_level'].astype(str) == '500').astype(int)
    else:
        df['is_grand_slam'] = 0
        df['is_masters'] = 0
        df['is_atp250'] = 0
        df['is_atp500'] = 0

    df['elo_diff_squared'] = df['elo_diff'] ** 2
    df['surface_elo_diff_squared'] = df['surface_elo_diff'] ** 2
    df['elo_ratio'] = np.where(df['p2_elo'] > 0, df['p1_elo'] / df['p2_elo'], 1.0)
    df['surface_elo_ratio'] = np.where(
        df['p2_surface_elo'] > 0, df['p1_surface_elo'] / df['p2_surface_elo'], 1.0
    )
    df['p1_combined_elo'] = df['p1_elo'] + df['p1_surface_elo']
    df['p2_combined_elo'] = df['p2_elo'] + df['p2_surface_elo']
    df['combined_elo_diff'] = df['p1_combined_elo'] - df['p2_combined_elo']

    df['form_diff'] = df['p1_recent_form'] - df['p2_recent_form']
    df['experience_diff'] = df['p1_total_matches'] - df['p2_total_matches']

    df['p1_surface_specialization'] = df['p1_surface_elo'] - df['p1_elo']
    df['p2_surface_specialization'] = df['p2_surface_elo'] - df['p2_elo']
    df['surface_specialization_diff'] = df['p1_surface_specialization'] - df['p2_surface_specialization']

    df['p1_elo_momentum'] = df['p1_elo'] - 1500
    df['p2_elo_momentum'] = df['p2_elo'] - 1500
    df['elo_momentum_diff'] = df['p1_elo_momentum'] - df['p2_elo_momentum']

    if 'p1_rank' in df.columns and 'p2_rank' in df.columns:
        df['rank_ratio'] = np.where(df['p2_rank'] > 0, df['p1_rank'] / df['p2_rank'], 1.0)
        df['rank_product'] = df['p1_rank'] * df['p2_rank']
    else:
        df['rank_ratio'] = 1.0
        df['rank_product'] = 250000

    if 'p1_age' in df.columns and 'p2_age' in df.columns:
        df['age_ratio'] = np.where(df['p2_age'] > 0, df['p1_age'] / df['p2_age'], 1.0)
        df['age_sum'] = df['p1_age'] + df['p2_age']
    else:
        df['age_ratio'] = 1.0
        df['age_sum'] = 50

    if 'p1_ht' in df.columns and 'p2_ht' in df.columns:
        df['height_ratio'] = np.where(df['p2_ht'] > 0, df['p1_ht'] / df['p2_ht'], 1.0)
        df['height_sum'] = df['p1_ht'] + df['p2_ht']
    else:
        df['height_ratio'] = 1.0
        df['height_sum'] = 370

    df['experience_ratio'] = np.where(
        df['p2_total_matches'] > 0, df['p1_total_matches'] / df['p2_total_matches'], 1.0
    )
    df['form_product'] = df['p1_recent_form'] * df['p2_recent_form']
    df['form_sum'] = df['p1_recent_form'] + df['p2_recent_form']
    df['elo_diff_abs'] = np.abs(df['elo_diff'])
    df['surface_elo_diff_abs'] = np.abs(df['surface_elo_diff'])
    df['elo_form_interaction'] = df['elo_diff'] * df['form_diff']
    df['elo_experience_interaction'] = df['elo_diff'] * df['experience_diff']

    # Only fill NaN in the newly added columns — leave existing data untouched
    new_cols = [c for c in df.columns if c not in existing_cols]
    df[new_cols] = df[new_cols].fillna(0)

    return df


def transform_for_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deterministic transform for predicting upcoming matches.
    P1 is always the first player (winner_id column), P2 the second (loser_id).
    No random swap, no target column (set to -1 as placeholder).
    All console output suppressed — clean for prediction use.
    """
    no_swap = np.zeros(len(df), dtype=bool)
    t = transform_for_classification(df, swap_mask=no_swap, verbose=False)
    t['target'] = -1
    return t


if __name__ == "__main__":
    from data_loader import load_all_atp_data
    from data_cleaning import clean_atp_data
    from feature_engineering import engineer_features

    print("Loading data...")
    df_raw = load_all_atp_data(1981, 2024)
    df_clean = clean_atp_data(df_raw)
    df_features = engineer_features(df_clean)

    print("\nTransforming for classification...")
    df_transformed = transform_for_classification(df_features)
    df_enhanced = add_advanced_features(df_transformed)

    output_path = "data/processed/transformed_matches.csv"
    df_transformed.to_csv(output_path, index=False)
    print(f"\nTransformed data saved to: {output_path}")

    feature_cols = get_feature_columns()
    adv_cols = get_advanced_feature_columns()
    print(f"\nBase features ({len(feature_cols)}): {feature_cols}")
    print(f"Advanced features ({len(adv_cols)}): {adv_cols}")
