"""
Unified training pipeline for the TennisPrefire prediction system.

Replaces both main.py (Random Forest) and maximize_accuracy.py (XGBoost).
Uses XGBoost by default — the better-performing model on this dataset.

Usage:
    python train.py                     # train with defaults from config.py
    python train.py --retune            # force new hyperparameter search
    python train.py --retrain           # re-train even if a cached model exists
    python train.py --model rf          # train Random Forest instead
"""

import argparse
import hashlib
import logging
import os
import pickle
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import Config
from data_cleaning import clean_atp_data, validate_cleaned_data
from data_loader import load_all_atp_data
from data_transformation import (
    add_advanced_features,
    get_advanced_feature_columns,
    get_feature_columns,
    transform_for_classification,
)
from diagnostics import analyze_feature_quality
from evaluate import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_decision_tree_sample,
    print_feature_importance_table,
)
from feature_engineering import TennisFeatureEngine
from model import (
    evaluate_model,
    evaluate_with_confidence,
    get_feature_importances,
    prepare_features,
    temporal_split,
)

warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data hash (reliable cache invalidation)
# ---------------------------------------------------------------------------

def _data_hash(X: pd.DataFrame, y: pd.Series) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(X, index=True).values.tobytes())
    h.update(pd.util.hash_pandas_object(y, index=True).values.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# XGBoost training
# ---------------------------------------------------------------------------

_XGB_PARAM_GRID = {
    'n_estimators':     [300, 500, 700, 1000],
    'max_depth':        [4, 5, 6, 7, 8],
    'learning_rate':    [0.01, 0.03, 0.05, 0.1],
    'subsample':        [0.8, 0.85, 0.9, 0.95],
    'colsample_bytree': [0.8, 0.85, 0.9, 0.95],
    'min_child_weight': [1, 3, 5, 7],
    'reg_alpha':        [0, 0.1, 0.5, 1.0],
    'reg_lambda':       [1, 1.5, 2, 3],
    'gamma':            [0, 0.1, 0.2, 0.5],
}


def _train_xgboost(X_train, y_train, X_val, y_val, cfg: Config) -> XGBClassifier:
    """
    Train XGBoost with randomised hyperparameter search.
    Caches both params and a fully trained model; skips retraining when data
    hash matches the cached model.
    """
    current_hash = _data_hash(X_train, y_train)

    meta_path  = Path(cfg.HYPERPARAMS_PATH)
    model_path = Path(cfg.MODEL_PATH)

    # --- try to load cached trained model ---
    if not cfg.FORCE_RETRAIN and model_path.exists() and meta_path.exists():
        try:
            with open(meta_path, 'rb') as f:
                meta = pickle.load(f)
            if meta.get('data_hash') == current_hash:
                with open(model_path, 'rb') as f:
                    bundle = pickle.load(f)
                model = bundle['model'] if isinstance(bundle, dict) else bundle
                val_acc = model.score(X_val, y_val)
                log.info("Loaded cached model (data unchanged)  val=%.4f", val_acc)
                return model
            else:
                log.info("Cached model outdated (data changed) — retraining")
        except Exception:
            log.warning("Could not load cached model; will retrain")

    # --- hyperparameter search ---
    best_params = None
    if not cfg.FORCE_RETUNE and meta_path.exists():
        try:
            with open(meta_path, 'rb') as f:
                meta = pickle.load(f)
            best_params = meta.get('best_params')
            if best_params:
                log.info("Using cached hyperparameters from %s", meta_path)
        except Exception:
            best_params = None

    if best_params is None:
        log.info("Hyperparameter search  n_iter=%d  cv=%d …", cfg.TUNING_N_ITER, cfg.TUNING_CV)
        base = XGBClassifier(random_state=cfg.RANDOM_STATE, n_jobs=-1, verbosity=0,
                             eval_metric='logloss')
        search = RandomizedSearchCV(
            base, _XGB_PARAM_GRID,
            n_iter=cfg.TUNING_N_ITER, cv=cfg.TUNING_CV,
            scoring='accuracy', n_jobs=-1,
            random_state=cfg.RANDOM_STATE, verbose=0,
        )
        search.fit(X_train, y_train)

        # Re-evaluate top-3 CV candidates on the held-out validation set
        top_idx = np.argsort(search.cv_results_['mean_test_score'])[-3:][::-1]
        best_val, best_params = -1.0, None
        for idx in top_idx:
            p = search.cv_results_['params'][idx]
            m = XGBClassifier(**p, random_state=cfg.RANDOM_STATE, n_jobs=-1,
                              verbosity=0, eval_metric='logloss')
            m.fit(X_train, y_train)
            vs = m.score(X_val, y_val)
            if vs > best_val:
                best_val, best_params = vs, p.copy()

        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, 'wb') as f:
            pickle.dump({'best_params': best_params, 'val_accuracy': best_val,
                         'data_hash': current_hash}, f)
        log.info("Best params saved  val=%.4f", best_val)

    # --- final model ---
    log.info("Fitting final XGBoost model …")
    model = XGBClassifier(**best_params, random_state=cfg.RANDOM_STATE, n_jobs=-1,
                          verbosity=0, eval_metric='logloss')
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
# Random Forest training
# ---------------------------------------------------------------------------

_RF_PARAM_GRID = {
    'n_estimators': [200, 300, 500],
    'max_depth':    [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf':  [1, 2, 4],
    'max_features': ['sqrt', 'log2', 0.3],
}


def _train_rf(X_train, y_train, X_val, y_val, cfg: Config) -> RandomForestClassifier:
    """Train a Random Forest with basic randomised search."""
    log.info("Hyperparameter search (Random Forest)  n_iter=%d …", cfg.TUNING_N_ITER)
    base = RandomForestClassifier(random_state=cfg.RANDOM_STATE, n_jobs=-1)
    search = RandomizedSearchCV(
        base, _RF_PARAM_GRID,
        n_iter=cfg.TUNING_N_ITER, cv=cfg.TUNING_CV,
        scoring='accuracy', n_jobs=-1,
        random_state=cfg.RANDOM_STATE, verbose=0,
    )
    search.fit(X_train, y_train)

    top_idx = np.argsort(search.cv_results_['mean_test_score'])[-3:][::-1]
    best_val, best_params = -1.0, None
    for idx in top_idx:
        p = search.cv_results_['params'][idx]
        m = RandomForestClassifier(**p, random_state=cfg.RANDOM_STATE, n_jobs=-1)
        m.fit(X_train, y_train)
        vs = m.score(X_val, y_val)
        if vs > best_val:
            best_val, best_params = vs, p.copy()

    log.info("Best RF params  val=%.4f", best_val)
    model = RandomForestClassifier(**best_params, random_state=cfg.RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(cfg: Config, model_type: str = 'xgb'):
    """Execute the full training pipeline end-to-end."""

    log.info("=" * 70)
    log.info("TENNISPREFIRE  ·  TRAINING PIPELINE  ·  model=%s", model_type.upper())
    log.info("=" * 70)

    for d in ("data/raw", "data/processed", "models", "plots"):
        Path(d).mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load ─────────────────────────────────────────────────────
    log.info("Step 1/8 · Loading ATP data (%d–%d)…", cfg.START_YEAR, cfg.END_YEAR)
    try:
        df_raw = load_all_atp_data(cfg.START_YEAR, cfg.END_YEAR, force_download=False)
        log.info("Loaded %d raw matches", len(df_raw))
    except Exception:
        log.exception("Failed to load data")
        return

    # ── Step 2: Clean ─────────────────────────────────────────────────────
    log.info("Step 2/8 · Cleaning data…")
    try:
        df_clean = clean_atp_data(df_raw)
        if not validate_cleaned_data(df_clean):
            log.error("Data validation failed — aborting")
            return
        df_clean.to_csv("data/processed/cleaned_atp_matches.csv", index=False)
        log.info("Cleaned: %d matches", len(df_clean))
    except Exception:
        log.exception("Failed to clean data")
        return

    # ── Step 3: Feature engineering (single pass) ────────────────────────
    log.info("Step 3/8 · Engineering features (single-pass engine)…")
    try:
        engine = TennisFeatureEngine(
            form_window=cfg.FORM_WINDOW,
            surface_window=cfg.SURFACE_WINDOW,
        )
        df_features = engine.fit_transform(
            df_clean,
            filter_early_matches=cfg.FILTER_EARLY_MATCHES,
            warmup_years=cfg.WARMUP_YEARS,
        )
        engine.save(cfg.ENGINE_PATH)
        df_features.to_csv("data/processed/atp_matches_with_features.csv", index=False)
        log.info("Features engineered for %d matches; engine state saved → %s",
                 len(df_features), cfg.ENGINE_PATH)
    except Exception:
        log.exception("Failed in feature engineering")
        return

    # ── Step 4: Classification transform + advanced features ─────────────
    log.info("Step 4/8 · Transforming for classification…")
    try:
        df_transformed = transform_for_classification(df_features, random_seed=cfg.RANDOM_STATE)
        df_enhanced    = add_advanced_features(df_transformed)
        df_enhanced.to_csv("data/processed/transformed_matches.csv", index=False)
        log.info("Transformed %d matches", len(df_enhanced))
    except Exception:
        log.exception("Failed in data transformation")
        return

    # ── Step 5: Split ─────────────────────────────────────────────────────
    log.info("Step 5/8 · Temporal split  train<=%s  val<=%s…",
             cfg.VAL_SPLIT_DATE, cfg.SPLIT_DATE)
    try:
        train_df, test_df, val_df = temporal_split(
            df_enhanced, split_date=cfg.SPLIT_DATE, val_split_date=cfg.VAL_SPLIT_DATE
        )
        if len(train_df) == 0:
            log.error("Training set is empty after split — check SPLIT_DATE in config.py")
            return

        all_feature_cols = (
            [f for f in get_feature_columns()          if f in df_enhanced.columns] +
            [f for f in get_advanced_feature_columns() if f in df_enhanced.columns]
        )
        X_train, y_train = prepare_features(train_df, all_feature_cols)
        X_val,   y_val   = prepare_features(val_df,   all_feature_cols)
        X_test,  y_test  = prepare_features(test_df,  all_feature_cols)
        log.info("Train=%d  Val=%d  Test=%d  Features=%d",
                 len(X_train), len(X_val), len(X_test), len(all_feature_cols))
    except Exception:
        log.exception("Failed in data splitting")
        return

    # ── Step 6: Train ─────────────────────────────────────────────────────
    log.info("Step 6/8 · Training %s model…", model_type.upper())
    try:
        if model_type == 'rf':
            model = _train_rf(X_train, y_train, X_val, y_val, cfg)
        else:
            model = _train_xgboost(X_train, y_train, X_val, y_val, cfg)

        train_acc = model.score(X_train, y_train)
        val_acc   = model.score(X_val,   y_val)
        log.info("Train acc=%.4f  Val acc=%.4f", train_acc, val_acc)
    except Exception:
        log.exception("Failed in model training")
        return

    # ── Step 7: Evaluate ──────────────────────────────────────────────────
    log.info("Step 7/8 · Evaluating on held-out test set…")
    try:
        results  = evaluate_model(model, X_test, y_test)
        test_acc = results['accuracy']
        log.info("Test accuracy: %.4f  (%.2f%%)", test_acc, test_acc * 100)

        log.info("Confidence-based accuracy:")
        for thr in [100, 150, 200, 250]:
            cr = evaluate_with_confidence(model, X_test, y_test, threshold=thr)
            log.info("  |elo_diff| > %3d → %.2f%%  on %d/%d matches",
                     thr, cr['accuracy'] * 100, cr['n_predictions'], len(X_test))
    except Exception:
        log.exception("Failed in evaluation")
        return

    # ── Step 8: Save + plots ──────────────────────────────────────────────
    log.info("Step 8/8 · Saving model and generating plots…")
    try:
        # Save model bundle (model + feature column list)
        Path(cfg.MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
        current_hash = _data_hash(X_train, y_train)
        with open(cfg.MODEL_PATH, 'wb') as f:
            pickle.dump({'model': model, 'feature_cols': all_feature_cols,
                         'model_type': model_type, 'test_accuracy': test_acc}, f)
        # Also update metadata for cache check
        meta_path = Path(cfg.HYPERPARAMS_PATH)
        if meta_path.exists():
            with open(meta_path, 'rb') as f:
                meta = pickle.load(f)
            meta['data_hash'] = current_hash
            with open(meta_path, 'wb') as f:
                pickle.dump(meta, f)

        log.info("Model saved → %s", cfg.MODEL_PATH)

        # Feature importance
        try:
            importances_df = get_feature_importances(model, all_feature_cols)
            print_feature_importance_table(importances_df.head(20))
            plot_feature_importance(importances_df, "plots/feature_importance.png")
        except Exception as e:
            log.warning("Feature importance plot skipped: %s", e)

        # Confusion matrix
        try:
            plot_confusion_matrix(results['confusion_matrix'], "plots/confusion_matrix.png")
        except Exception as e:
            log.warning("Confusion matrix plot skipped: %s", e)

        # Decision tree (RF only — XGBoost has no single tree to render this way)
        if model_type == 'rf':
            try:
                plot_decision_tree_sample(
                    model, all_feature_cols, tree_index=0, max_depth=4,
                    save_path="plots/decision_tree_sample.png",
                )
            except Exception as e:
                log.warning("Decision tree plot skipped: %s", e)

    except Exception:
        log.exception("Failed while saving / plotting")
        return

    # ── Summary ───────────────────────────────────────────────────────────
    log.info("=" * 70)
    log.info("TRAINING COMPLETE")
    log.info("  Model type :  %s", model_type.upper())
    log.info("  Test acc   :  %.4f  (%.2f%%)", test_acc, test_acc * 100)
    log.info("  Model      →  %s", cfg.MODEL_PATH)
    log.info("  Engine     →  %s", cfg.ENGINE_PATH)
    log.info("=" * 70)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the TennisPrefire prediction model."
    )
    parser.add_argument(
        "--model", choices=["xgb", "rf"], default="xgb",
        help="Model to train: xgb (XGBoost, default) or rf (Random Forest)",
    )
    parser.add_argument(
        "--retune", action="store_true",
        help="Force a new hyperparameter search (ignores cached params)",
    )
    parser.add_argument(
        "--retrain", action="store_true",
        help="Force retraining even if a valid cached model exists",
    )
    args = parser.parse_args()

    cfg = Config()
    if args.retune:
        cfg.FORCE_RETUNE = True
    if args.retrain:
        cfg.FORCE_RETRAIN = True

    run(cfg, model_type=args.model)
