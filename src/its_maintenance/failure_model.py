"""Failure prediction models using Random Forest and XGBoost."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def train_rf_model(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """Train Random Forest classifier with balanced class weights.

    Args:
        X_train: Training feature matrix
        y_train: Training labels

    Returns:
        Trained RandomForestClassifier
    """
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def train_xgb_model(X_train: np.ndarray, y_train: np.ndarray) -> XGBClassifier:
    """Train XGBoost classifier with calculated scale_pos_weight.

    Args:
        X_train: Training feature matrix
        y_train: Training labels

    Returns:
        Trained XGBClassifier
    """
    # Calculate scale_pos_weight for imbalanced data
    n_negative = np.sum(y_train == 0)
    n_positive = np.sum(y_train == 1)
    scale_pos_weight = n_negative / n_positive if n_positive > 0 else 1.0

    model = XGBClassifier(
        n_estimators=100,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    return model


def ensemble_predict(rf_model: RandomForestClassifier, xgb_model: XGBClassifier, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Make ensemble predictions by averaging probabilities from both models.

    Args:
        rf_model: Trained Random Forest model
        xgb_model: Trained XGBoost model
        X: Feature matrix for prediction

    Returns:
        Tuple of (predictions, probabilities)
    """
    # Get probability predictions from both models
    rf_proba = rf_model.predict_proba(X)[:, 1]
    xgb_proba = xgb_model.predict_proba(X)[:, 1]

    # Average the probabilities
    avg_proba = (rf_proba + xgb_proba) / 2.0

    # Convert probabilities to binary predictions
    predictions = (avg_proba >= 0.5).astype(int)

    return predictions, avg_proba


def get_feature_importance(rf_model: RandomForestClassifier, xgb_model: XGBClassifier, feature_names: list[str]) -> dict[str, float]:
    """Get averaged feature importance from both models.

    Args:
        rf_model: Trained Random Forest model
        xgb_model: Trained XGBoost model
        feature_names: List of feature names

    Returns:
        Dictionary mapping feature names to importance scores
    """
    # Get feature importance from both models
    rf_importance = rf_model.feature_importances_
    xgb_importance = xgb_model.feature_importances_

    # Average the importances
    avg_importance = (rf_importance + xgb_importance) / 2.0

    # Create dictionary mapping feature names to importance scores
    importance_dict = {
        name: float(importance)
        for name, importance in zip(feature_names, avg_importance)
    }

    return importance_dict
