"""
Central configuration for TennisPrefire.

All tuneable parameters live here. Edit once; every script picks up the change.

Author: Aarush Channur
"""

from dataclasses import dataclass


@dataclass
class Config:
    # Data range
    START_YEAR: int = 1981
    END_YEAR:   int = 2025
    DATA_DIR:   str = "data/raw"

    # Feature engineering
    FORM_WINDOW:          int  = 50    # recent-form rolling window (matches)
    SURFACE_WINDOW:       int  = 20    # surface win-rate rolling window
    WARMUP_YEARS:         int  = 2     # years used only for ELO warm-up, not training
    FILTER_EARLY_MATCHES: bool = True

    # Temporal split
    SPLIT_DATE:     str = '2023-01-01'   # train / test boundary
    VAL_SPLIT_DATE: str = '2022-01-01'   # train / validation boundary

    # Reproducibility
    RANDOM_STATE: int = 42

    # Hyperparameter search
    FORCE_RETUNE:  bool = False
    FORCE_RETRAIN: bool = False
    TUNING_N_ITER: int  = 75
    TUNING_CV:     int  = 3

    # Saved artefact paths
    MODEL_PATH:       str = "models/tennis_model.pkl"
    ENGINE_PATH:      str = "models/feature_engine.pkl"
    HYPERPARAMS_PATH: str = "models/best_hyperparams.pkl"
