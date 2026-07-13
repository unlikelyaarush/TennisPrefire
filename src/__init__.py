"""
TennisPrefire — ATP match prediction package.

Author: Aarush Channur
"""

from .data_cleaning import clean_atp_data, validate_cleaned_data
from .data_loader import load_all_atp_data
from .data_transformation import (
    add_advanced_features,
    get_advanced_feature_columns,
    get_feature_columns,
    transform_for_classification,
    transform_for_prediction,
)
from .diagnostics import analyze_feature_quality, check_data_distribution
from .feature_engineering import TennisFeatureEngine, engineer_features
from .model import (
    evaluate_model,
    evaluate_with_confidence,
    get_feature_importances,
    load_model,
    predict_with_confidence,
    prepare_features,
    save_model,
    temporal_split,
    train_random_forest,
)

__author__ = "Aarush Channur"

__all__ = [
    "load_all_atp_data",
    "clean_atp_data", "validate_cleaned_data",
    "TennisFeatureEngine", "engineer_features",
    "transform_for_classification", "transform_for_prediction",
    "get_feature_columns", "get_advanced_feature_columns", "add_advanced_features",
    "temporal_split", "prepare_features", "train_random_forest",
    "evaluate_model", "evaluate_with_confidence", "predict_with_confidence",
    "get_feature_importances", "save_model", "load_model",
    "analyze_feature_quality", "check_data_distribution",
]
