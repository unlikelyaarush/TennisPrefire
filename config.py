"""
Central configuration for the TennisPrefire prediction system.

Edit values here; all other scripts import from this module so you never
have to hunt through multiple files to change a setting.
"""

from dataclasses import dataclass, field


@dataclass
class Config:
    # ── Data ──────────────────────────────────────────────────────────────
    START_YEAR: int = 1981
    END_YEAR:   int = 2025
    DATA_DIR:   str = "data/raw"

    # ── Feature engineering ───────────────────────────────────────────────
    FORM_WINDOW:    int  = 50    # rolling window for recent-form (matches)
    SURFACE_WINDOW: int  = 20    # rolling window for surface win-rate
    WARMUP_YEARS:   int  = 2     # years used purely for ELO/form warm-up
    FILTER_EARLY_MATCHES: bool = True

    # ── Temporal split ────────────────────────────────────────────────────
    SPLIT_DATE:     str = '2023-01-01'  # train / test boundary
    VAL_SPLIT_DATE: str = '2022-01-01'  # train / validation boundary

    # ── Model ─────────────────────────────────────────────────────────────
    RANDOM_STATE: int = 42

    # ── Hyperparameter search ─────────────────────────────────────────────
    FORCE_RETUNE:  bool = False   # set True to ignore cached params
    FORCE_RETRAIN: bool = False   # set True to ignore a cached model
    TUNING_N_ITER: int  = 75      # RandomizedSearchCV iterations
    TUNING_CV:     int  = 3       # number of cross-validation folds

    # ── Saved artefact paths ──────────────────────────────────────────────
    MODEL_PATH:      str = "models/tennis_model.pkl"
    ENGINE_PATH:     str = "models/feature_engine.pkl"
    HYPERPARAMS_PATH: str = "models/best_hyperparams.pkl"
