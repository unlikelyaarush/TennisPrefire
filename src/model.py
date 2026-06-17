"""
Model training module for tennis match prediction.
Implements Random Forest classifier with temporal train-test split.
"""

import os
import pickle
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split

warnings.filterwarnings('ignore', category=RuntimeWarning)


def temporal_split(
    df: pd.DataFrame,
    split_date: str = '2024-01-01',
    val_split_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Perform temporal train-validation-test split.
    Works on a copy of the DataFrame to avoid mutating the caller's data.
    """
    df = df.copy()
    df['tourney_date'] = pd.to_datetime(df['tourney_date'])
    split_date = pd.to_datetime(split_date)

    if val_split_date:
        val_split_date = pd.to_datetime(val_split_date)
        train_df = df[df['tourney_date'] < val_split_date].copy()
        val_df = df[(df['tourney_date'] >= val_split_date) & (df['tourney_date'] < split_date)].copy()
        test_df = df[df['tourney_date'] >= split_date].copy()

        print("Temporal split (train/val/test):")
        print(f"  Train: {len(train_df)} matches (before {val_split_date.date()})")
        print(f"  Val:   {len(val_df)} matches ({val_split_date.date()} to {split_date.date()})")
        print(f"  Test:  {len(test_df)} matches (from {split_date.date()} onwards)")
    else:
        train_df = df[df['tourney_date'] < split_date].copy()
        test_df = df[df['tourney_date'] >= split_date].copy()
        val_df = None

        print("Temporal split (train/test):")
        print(f"  Train: {len(train_df)} matches (before {split_date.date()})")
        print(f"  Test:  {len(test_df)} matches (from {split_date.date()} onwards)")

    if len(test_df) < 1000:
        print(f"  Warning: Test set is very small ({len(test_df)} matches).")
        print("  Using alternative split at 2023-01-01 instead...")
        split_date = pd.to_datetime('2023-01-01')
        if val_split_date:
            val_split_date = pd.to_datetime('2022-01-01')
            train_df = df[df['tourney_date'] < val_split_date].copy()
            val_df = df[(df['tourney_date'] >= val_split_date) & (df['tourney_date'] < split_date)].copy()
            test_df = df[df['tourney_date'] >= split_date].copy()
            print(f"  Updated — Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        else:
            train_df = df[df['tourney_date'] < split_date].copy()
            test_df = df[df['tourney_date'] >= split_date].copy()
            print(f"  Updated — Train: {len(train_df)}, Test: {len(test_df)}")

    return train_df, test_df, val_df


def prepare_features(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare feature matrix and target vector, filling missing values sensibly."""
    available_cols = [col for col in feature_cols if col in df.columns]
    missing_cols = [col for col in feature_cols if col not in df.columns]

    if missing_cols:
        print(f"Warning: Missing features (will be skipped): {missing_cols}")

    X = df[available_cols].copy()
    y = df['target'].copy()

    for col in available_cols:
        if X[col].isna().any():
            if col.endswith('_diff'):
                X[col] = X[col].fillna(0)
            elif 'rank' in col:
                X[col] = X[col].fillna(1000)
            elif 'form' in col:
                X[col] = X[col].fillna(0.5)
            elif 'elo' in col:
                X[col] = X[col].fillna(1500)
            else:
                median_val = X[col].median()
                X[col] = X[col].fillna(0 if pd.isna(median_val) else median_val)

    return X, y


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    random_state: int = 42,
    n_jobs: int = -1,
    use_hyperparameter_tuning: bool = False,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    tuning_method: str = 'randomized',
    n_iter: int = 20,
    force_retune: bool = False,
) -> RandomForestClassifier:
    """
    Train Random Forest classifier with optional hyperparameter tuning.
    Caches best hyperparameters to avoid retuning on every run.
    """
    if use_hyperparameter_tuning:
        if X_val is None or y_val is None:
            raise ValueError("X_val and y_val are required for hyperparameter tuning")

        best_params_path = "models/best_hyperparameters.pkl"

        if not force_retune and os.path.exists(best_params_path):
            try:
                print(f"\nLoading cached best hyperparameters from {best_params_path}...")
                with open(best_params_path, 'rb') as f:
                    cached_data = pickle.load(f)
                best_params = cached_data['best_params']
                cached_val_acc = cached_data.get('validation_accuracy')
                cached_cv_score = cached_data.get('cv_score')

                print(f"Using cached parameters: {best_params}")
                if cached_val_acc:
                    print(f"Cached validation accuracy: {cached_val_acc:.4f} ({cached_val_acc:.2%})")
                if cached_cv_score:
                    print(f"Cached CV score: {cached_cv_score:.4f} ({cached_cv_score:.2%})")

                rf_model = RandomForestClassifier(**best_params, random_state=random_state, n_jobs=n_jobs)
                print("Training model with cached hyperparameters...")
                rf_model.fit(X_train, y_train)

                val_accuracy = rf_model.score(X_val, y_val)
                train_accuracy = rf_model.score(X_train, y_train)
                print(f"Current validation accuracy: {val_accuracy:.4f} ({val_accuracy:.2%})")
                print(f"Current training accuracy:   {train_accuracy:.4f} ({train_accuracy:.2%})")

                return rf_model
            except Exception as e:
                print(f"⚠ Error loading cached parameters: {e}")
                print("Performing fresh hyperparameter tuning...")

        print(f"\nPerforming hyperparameter tuning ({tuning_method} search)...")
        print("(This will be cached for future runs — set force_retune=True to retune)")

        param_grid = {
            'n_estimators': [200, 300, 400, 500],
            'max_depth': [10, 15, 20, 25],
            'min_samples_split': [5, 10, 15],
            'min_samples_leaf': [2, 4, 6],
            'max_features': ['sqrt', 'log2'],
            'bootstrap': [True],
        }

        base_model = RandomForestClassifier(random_state=random_state, n_jobs=n_jobs)

        if tuning_method == 'grid':
            print("Using GridSearchCV (this may take a while)...")
            search = GridSearchCV(base_model, param_grid, cv=4, scoring='accuracy',
                                  n_jobs=n_jobs, verbose=1)
        else:
            print(f"Using RandomizedSearchCV with {n_iter} iterations (cv=4)...")
            search = RandomizedSearchCV(base_model, param_distributions=param_grid,
                                        n_iter=n_iter, cv=4, scoring='accuracy',
                                        n_jobs=n_jobs, random_state=random_state, verbose=1)

        search.fit(X_train, y_train)

        # Evaluate top CV candidates on validation set to guard against overfitting.
        # Reduced to top 3 to limit retraining overhead.
        print("\nEvaluating top candidates on validation set to prevent overfitting...")
        candidates = search.cv_results_
        top_n = min(3, len(candidates['params']))
        top_indices = np.argsort(candidates['mean_test_score'])[-top_n:][::-1]

        best_val_score = -1
        best_val_idx = -1
        best_val_params = None

        for idx in top_indices:
            params = candidates['params'][idx]
            cv_score = candidates['mean_test_score'][idx]

            model = RandomForestClassifier(**params, random_state=random_state, n_jobs=n_jobs)
            model.fit(X_train, y_train)
            val_score = model.score(X_val, y_val)

            print(f"  CV: {cv_score:.4f}  Val: {val_score:.4f}  Params: {params}")

            if val_score > best_val_score:
                best_val_score = val_score
                best_val_idx = idx
                best_val_params = params

        print(f"\nBest parameters (by validation accuracy): {best_val_params}")
        print(f"CV score: {candidates['mean_test_score'][best_val_idx]:.4f}")
        print(f"Validation accuracy: {best_val_score:.4f} ({best_val_score:.2%})")

        rf_model = RandomForestClassifier(**best_val_params, random_state=random_state, n_jobs=n_jobs)
        rf_model.fit(X_train, y_train)

        val_accuracy = rf_model.score(X_val, y_val)
        train_accuracy = rf_model.score(X_train, y_train)
        gap = train_accuracy - val_accuracy

        print(f"\nFinal model performance:")
        print(f"  Training:   {train_accuracy:.4f} ({train_accuracy:.2%})")
        print(f"  Validation: {val_accuracy:.4f} ({val_accuracy:.2%})")
        print(f"  Overfitting gap: {gap:.4f} ({gap:.2%})")
        if gap > 0.10:
            print("  ⚠ Warning: Large overfitting gap (>10%)")
        else:
            print("  ✓ Overfitting gap is acceptable")

        Path(best_params_path).parent.mkdir(parents=True, exist_ok=True)
        with open(best_params_path, 'wb') as f:
            pickle.dump({
                'best_params': best_val_params,
                'validation_accuracy': val_accuracy,
                'cv_score': candidates['mean_test_score'][best_val_idx],
                'train_accuracy': train_accuracy,
                'tuning_method': tuning_method,
                'n_iter': n_iter,
            }, f)
        print(f"\n✓ Best hyperparameters saved to: {best_params_path}")
        print("  (Will be reused on next run unless force_retune=True)")

        return rf_model

    print(f"\nTraining Random Forest with {n_estimators} trees (fixed hyperparameters)...")
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
    )
    rf_model.fit(X_train, y_train)
    print("Training complete!")
    return rf_model


def predict_with_confidence(
    model: RandomForestClassifier,
    X: pd.DataFrame,
    elo_diff_col: str = 'elo_diff',
    threshold: int = 150,
):
    """
    Make predictions only on high-confidence matches (large ELO difference).
    Returns numpy arrays to ensure safe in-place assignment.
    """
    probabilities = model.predict_proba(X)[:, 1]
    predictions = np.array(model.predict(X))  # Ensure numpy array for safe mutation

    elo_diff_abs = np.abs(np.array(X[elo_diff_col]))
    confidence_mask = elo_diff_abs > threshold

    predictions_with_conf = predictions.copy()
    predictions_with_conf[~confidence_mask] = -1  # -1 = no prediction

    return predictions_with_conf, confidence_mask, probabilities


def evaluate_with_confidence(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: int = 150,
) -> dict:
    """Evaluate model on high-confidence matches only."""
    preds, mask, probs = predict_with_confidence(model, X_test, threshold=threshold)

    if mask.sum() == 0:
        return {'accuracy': 0, 'coverage': 0, 'n_predictions': 0, 'threshold': threshold}

    accuracy = accuracy_score(np.array(y_test)[mask], preds[mask])
    coverage = mask.mean()

    return {
        'accuracy': accuracy,
        'coverage': coverage,
        'n_predictions': int(mask.sum()),
        'threshold': threshold,
    }


def evaluate_model(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Evaluate model performance and print a summary."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    results = {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'classification_report': report,
        'predictions': y_pred,
    }

    print(f"\n{'='*50}")
    print("MODEL EVALUATION")
    print(f"{'='*50}")
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy:.2%})")
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              Lose  Win")
    print(f"Actual Lose    {cm[0,0]:4d}  {cm[0,1]:4d}")
    print(f"       Win     {cm[1,0]:4d}  {cm[1,1]:4d}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return results


def get_feature_importances(model: RandomForestClassifier, feature_cols: List[str]) -> pd.DataFrame:
    """Get feature importances from trained model with a mismatch warning."""
    n_model_features = len(model.feature_importances_)
    n_col_features = len(feature_cols)

    if n_col_features != n_model_features:
        print(
            f"Warning: feature_cols length ({n_col_features}) does not match "
            f"model feature count ({n_model_features}). Truncating to {n_model_features}."
        )

    importances = pd.DataFrame({
        'feature': feature_cols[:n_model_features],
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False)

    return importances


def save_model(model: RandomForestClassifier, filepath: str):
    """Save trained model to file, creating parent directories as needed."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to: {filepath}")


def load_model(filepath: str) -> RandomForestClassifier:
    """Load trained model from file."""
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    return model


if __name__ == "__main__":
    from data_transformation import get_feature_columns

    print("This module should be called from main.py")
    print("Feature columns:", get_feature_columns())
